"""GRPO (Group Relative Policy Optimization) with verifiable MuJoCo physics rewards.

Starts from an SFT warm-start checkpoint (merged into base weights) and attaches a fresh
LoRA adapter for RL optimization. Disabling the RL adapter yields exact reference-policy
log-probabilities for KL regularization at zero extra GPU memory—preserving general VLM
visual grounding for real-video transfer while directly optimizing metric 3D accuracy,
intermediate rollout steps, toppling, and table-stay classification.

    python -m physwm.vlm.grpo --config configs/sft_qwen3vl2b.yaml \
        --data $WM/data_v2 --train-split train --init-lora $WM/runs/rollout/adapter \
        --style rollout --out $WM/runs/grpo_rollout
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from physwm import geometry as G
from physwm.eval.metrics import gt_centers_cam
from physwm.schema import Episode, load_split
from physwm.vlm.parse import parse_direct, parse_rollout
from physwm.vlm.prompts import build_messages, input_images, prompt_text


def compute_physics_reward(
    raw_text: str,
    ep: Episode,
    style: str = "rollout",
    cf_anchor: dict | None = None,
) -> tuple[float, dict]:
    """Deterministic verifiable physics reward for one completion.

    Components:
      - Unparseable / missing target penalty: -2.0
      - 3D position reward: -(target_err + 0.5 * all_err), each clipped at 1.5 m
      - Intermediate step reward (rollout style): -0.3 * mean intermediate delta L2 error
      - Discrete physics outcomes: +0.25 * toppled_acc + 0.25 * on_table_acc
      - Optional Counterfactual GRPO (``cf_anchor``):
          - Action variants (reverse/half/double): -0.75 * paired world effect error
          - Visual variants (recolor/elevation):   -0.75 * invariance drift
    """
    gt_t1 = gt_centers_cam(ep, 1.0)
    st1 = ep.state_at(1.0)
    if style == "rollout":
        parsed = parse_rollout(raw_text, ep)
    elif style == "direct":
        parsed = parse_direct(raw_text, ep)
    else:
        raise ValueError(f"GRPO supports style 'rollout' or 'direct', got {style!r}")

    if not parsed.get("parsed"):
        return -2.0, {"parsed": 0.0, "target_err": 1.5, "topple_acc": 0.0, "table_acc": 0.0, "cf_err": 1.5}

    errs = []
    target_err = 1.5
    topple_hits, table_hits = [], []
    objs = parsed["objects"]
    tp_map = parsed.get("toppled") or {}
    ot_map = parsed.get("on_table") or {}
    for i, o in enumerate(ep.objects):
        k = str(o.id)
        p = objs.get(k)
        if p is None:
            e = 1.5
        else:
            e = min(1.5, float(np.linalg.norm(np.asarray(p, float) - gt_t1[i])))
        errs.append(e)
        if i == ep.action.target:
            target_err = e
        if tp_map.get(k) is not None:
            topple_hits.append(float(bool(tp_map[k]) == bool(st1[i].toppled)))
        else:
            topple_hits.append(0.0)
        if ot_map.get(k) is not None:
            table_hits.append(float(bool(ot_map[k]) == bool(st1[i].on_table)))
        else:
            table_hits.append(0.0)

    all_err = float(np.mean(errs))
    topple_acc = float(np.mean(topple_hits))
    table_acc = float(np.mean(table_hits))
    # Balanced topple F1 bonus so RL rewards catching true topples (minority class) rather than hedging False
    tp = sum(1 for i, o in enumerate(ep.objects) if bool(st1[i].toppled) and tp_map.get(str(o.id)) is True)
    fp = sum(1 for i, o in enumerate(ep.objects) if (not bool(st1[i].toppled)) and tp_map.get(str(o.id)) is True)
    fn = sum(1 for i, o in enumerate(ep.objects) if bool(st1[i].toppled) and tp_map.get(str(o.id)) is not True)
    has_pos_topple = (tp + fn) > 0
    topple_f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    topple_score = (0.4 * topple_acc + 0.6 * topple_f1) if has_pos_topple else topple_acc

    # Intermediate step trajectory accuracy (only for rollout style)
    step_pen = 0.0
    if style == "rollout" and parsed.get("steps"):
        p0_world = np.asarray([s.pos for s in ep.state_at(0.0)], dtype=float)
        step_errs = []
        for t_key, step_rec in parsed["steps"].items():
            try:
                tf = float(t_key)
                st_t = ep.state_at(tf)
            except (KeyError, ValueError):
                continue
            gt_d = G.world_delta_to_ego(
                np.asarray([s.pos for s in st_t], float) - p0_world, ep.camera.cam2world
            )
            for i, o in enumerate(ep.objects):
                pd = step_rec["delta"].get(str(o.id))
                step_errs.append(min(1.5, float(np.linalg.norm(np.asarray(pd, float) - gt_d[i])))
                                 if pd is not None else 1.5)
        if step_errs:
            step_pen = 0.3 * float(np.mean(step_errs))

    # Optional Counterfactual GRPO causal effect / invariance term
    cf_err = 0.0
    cf_pen = 0.0
    if cf_anchor is not None:
        tk = str(ep.action.target)
        p_var_cam = objs.get(tk)
        p_orig_world = cf_anchor.get("orig_pred_world")
        gt_delta_world = cf_anchor["gt_delta_world"]
        if p_var_cam is not None and p_orig_world is not None:
            p_var_world = G.cam_to_world(np.asarray(p_var_cam, float), ep.camera.cam2world)
            pred_delta_world = p_var_world - np.asarray(p_orig_world, float)
            cf_err = min(1.5, float(np.linalg.norm(pred_delta_world - gt_delta_world)))
        else:
            cf_err = 1.5
        cf_pen = 0.75 * cf_err

    reward = -(target_err + 0.5 * all_err) - step_pen - cf_pen + 0.35 * topple_score + 0.25 * table_acc
    return float(reward), {
        "parsed": 1.0,
        "target_err": target_err,
        "all_err": all_err,
        "topple_acc": topple_acc,
        "topple_f1": topple_f1,
        "table_acc": table_acc,
        "cf_err": cf_err,
    }


def _completion_logprobs(model, inputs: dict, prompt_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probabilities on completion tokens only, shape (G, L_comp)."""
    out = model(**inputs)
    logits = out.logits[:, prompt_len - 1:-1, :].float()
    targets = inputs["input_ids"][:, prompt_len:]
    logp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = inputs["attention_mask"][:, prompt_len:].float()
    return logp, mask


def main():
    ap = argparse.ArgumentParser(description="GRPO trainer with verifiable MuJoCo physics rewards")
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--init-lora", default=None, help="SFT warm-start adapter to continue with GRPO")
    ap.add_argument("--kl-ref", default="sft", choices=["sft", "base"],
                    help="reference policy for KL regularization: 'sft' (warm-start) or 'base' (pretrained VLM)")
    ap.add_argument("--style", default="rollout", choices=["rollout", "direct"])
    ap.add_argument("--frames", default="0")
    ap.add_argument("--no-action", action="store_true")
    ap.add_argument("--group-size", type=int, default=8, help="G rollouts per episode")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--cf-mode", action="store_true",
                    help="Counterfactual GRPO (CF-GRPO): optimize paired causal effect & invariance rewards on matched families")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from physwm.vlm.infer import token_budget

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    frames = tuple(int(v) for v in args.frames.split(",") if v.strip())
    include_action = not args.no_action
    items = load_split(args.data, args.train_split)[: args.limit]

    cf_pairs = []
    non_cf_items = []
    if args.cf_mode:
        by_fam: dict[str, dict[str, tuple[Path, Episode]]] = {}
        for d, ep in items:
            cfp = d / "counterfactual.json"
            if cfp.exists():
                m = json.loads(cfp.read_text())
                by_fam.setdefault(m["family_id"], {})[m["variant"]] = (d, ep)
            else:
                non_cf_items.append((d, ep))
        for fam in by_fam.values():
            if "original" in fam:
                bd, bep = fam["original"]
                for var, (vd, vep) in fam.items():
                    if var != "original":
                        cf_pairs.append((bd, bep, vd, vep, var))
        if not cf_pairs:
            raise ValueError("--cf-mode requires matched counterfactual families with counterfactual.json")
        print(f"CF-GRPO enabled: {len(cf_pairs)} matched (original, variant) pairs, {len(non_cf_items)} regular episodes", flush=True)

    processor = AutoProcessor.from_pretrained(cfg["model"])
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    )
    # On >=60 GB GPUs (A100-80GB), skip gradient checkpointing completely so KV-cache generate() runs at full speed (~10x faster).
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    use_gc = bool(cfg.get("gradient_checkpointing")) and vram_gb < 60.0
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    print(f"GPU VRAM={vram_gb:.1f} GB -> gradient_checkpointing={use_gc}", flush=True)
    lcfg = cfg["lora"]
    if args.init_lora:
        model = PeftModel.from_pretrained(model, args.init_lora, adapter_name="default", is_trainable=True)
        if args.kl_ref == "sft":
            model.load_adapter(args.init_lora, adapter_name="ref", is_trainable=False)
            model.set_adapter("default")
    else:
        model = get_peft_model(model, LoraConfig(
            r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=0.0,
            target_modules=lcfg["target_modules"], task_type="CAUSAL_LM",
        ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    (out / "config.json").write_text(json.dumps({
        "model": cfg["model"], "init_lora": args.init_lora, "style": args.style,
        "frames": list(frames), "include_action": include_action, "group_size": args.group_size,
        "kl_beta": args.kl_beta, "lr": args.lr, "max_steps": args.max_steps, "seed": args.seed,
    }, indent=1))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    log_f = open(out / "grpo_log.jsonl", "a")
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    step = micro = 0
    stats_buf = []

    while step < args.max_steps:
        cf_anchor = None
        if use_gc:
            for m in model.modules():
                if hasattr(m, "gradient_checkpointing"):
                    m.gradient_checkpointing = False
        model.eval()
        model.config.use_cache = True
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = True

        use_cf_pair = args.cf_mode and (not non_cf_items or float(rng.random()) < 0.8)
        if use_cf_pair:
            bd, base_ep, d, ep, variant = cf_pairs[int(rng.integers(len(cf_pairs)))]
            # Greedy anchor on original episode to measure causal delta & invariance drift
            base_imgs = input_images(bd, base_ep, frames=frames, views=(0,))
            base_prompt = prompt_text(base_ep, "B", style=args.style, frames=frames, include_action=include_action)
            base_in = processor.apply_chat_template(
                [build_messages(base_prompt, base_imgs)], tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt",
            ).to("cuda")
            with torch.no_grad():
                base_out = model.generate(
                    **base_in, max_new_tokens=token_budget(args.style, len(base_ep.objects)),
                    do_sample=False, use_cache=True,
                )
            base_txt = processor.batch_decode(
                base_out[:, base_in["input_ids"].shape[1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            base_parsed = parse_rollout(base_txt, base_ep) if args.style == "rollout" else parse_direct(base_txt, base_ep)
            tk = str(base_ep.action.target)
            orig_cam = base_parsed["objects"].get(tk) if base_parsed.get("parsed") else None
            orig_world = (G.cam_to_world(np.asarray(orig_cam, float), base_ep.camera.cam2world)
                          if orig_cam is not None else None)
            gt_delta_world = (np.asarray(ep.state_at(1.0)[ep.action.target].pos, float)
                              - np.asarray(base_ep.state_at(1.0)[base_ep.action.target].pos, float))
            cf_anchor = {"orig_pred_world": orig_world, "gt_delta_world": gt_delta_world, "variant": variant}
        else:
            pool = non_cf_items if (args.cf_mode and non_cf_items) else items
            d, ep = pool[int(rng.integers(len(pool)))]

        images = input_images(d, ep, frames=frames, views=(0,))
        p_text = prompt_text(ep, "B", style=args.style, frames=frames, include_action=include_action)
        msgs = [build_messages(p_text, images)]
        prompt_inputs = processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to("cuda")
        prompt_len = int(prompt_inputs["input_ids"].shape[1])
        max_new = token_budget(args.style, len(ep.objects))

        # 1. Sample G rollouts with gradient checkpointing disabled so KV-cache is truly active
        with torch.no_grad():
            gen_ids = model.generate(
                **prompt_inputs, max_new_tokens=max_new, do_sample=True,
                temperature=args.temperature, top_p=0.95, num_return_sequences=args.group_size,
                use_cache=True,
            ).clone()
        model.config.use_cache = False
        if use_gc:
            for m in model.modules():
                if hasattr(m, "gradient_checkpointing"):
                    m.gradient_checkpointing = True
        comp_texts = processor.batch_decode(
            gen_ids[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        # 2. Compute verifiable physics rewards & group-normalized advantages
        rewards, infos = zip(*(compute_physics_reward(t, ep, style=args.style, cf_anchor=cf_anchor) for t in comp_texts))
        r_arr = np.asarray(rewards, dtype=np.float32)
        if float(r_arr.std()) < 1e-6:
            continue  # zero variance group provides no gradient signal
        adv = torch.tensor((r_arr - r_arr.mean()) / (r_arr.std() + 1e-6), device="cuda")

        # 3. Build full sequence batch (repeat visual tensors G times; pad mm_token_type_ids with 0s for text completions)
        pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        attn_mask = (gen_ids != pad_id).long()
        attn_mask[:, :prompt_len] = 1
        full_inputs = {"input_ids": gen_ids, "attention_mask": attn_mask}
        for k in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            if k in prompt_inputs:
                v = prompt_inputs[k]
                full_inputs[k] = v.repeat(args.group_size, *([1] * (v.ndim - 1)))
        if "mm_token_type_ids" in prompt_inputs:
            mm_p = prompt_inputs["mm_token_type_ids"].repeat(args.group_size, 1)
            mm_c = torch.zeros((args.group_size, gen_ids.shape[1] - prompt_len),
                               dtype=mm_p.dtype, device=mm_p.device)
            full_inputs["mm_token_type_ids"] = torch.cat([mm_p, mm_c], dim=1)

        # 4. Reference logprobs (zero extra base-model VRAM via adapter switching)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            if args.init_lora and args.kl_ref == "sft":
                model.set_adapter("ref")
                ref_logp, comp_mask = _completion_logprobs(model, full_inputs, prompt_len)
                model.set_adapter("default")
            else:
                with model.disable_adapter():
                    ref_logp, comp_mask = _completion_logprobs(model, full_inputs, prompt_len)

        # 5. Policy logprobs + GRPO loss with Schulman KL estimator
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pol_logp, _ = _completion_logprobs(model, full_inputs, prompt_len)
            # KL(pi || ref) approx: exp(ref - pol) - (ref - pol) - 1
            log_ratio = (ref_logp - pol_logp).clamp(-10.0, 10.0)
            kl = torch.exp(log_ratio) - log_ratio - 1.0
            per_tok_loss = -(pol_logp * adv[:, None]) + args.kl_beta * kl
            denom = comp_mask.sum(dim=-1).clamp_min(1.0)
            loss = ((per_tok_loss * comp_mask).sum(dim=-1) / denom).mean() / args.grad_accum

        loss.backward()
        stats_buf.append({
            "reward": float(r_arr.mean()),
            "target_err": float(np.mean([x["target_err"] for x in infos])),
            "topple_acc": float(np.mean([x["topple_acc"] for x in infos])),
            "topple_f1": float(np.mean([x.get("topple_f1", 0.0) for x in infos])),
            "kl": float(((kl * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)).item()),
            "loss": float(loss.item() * args.grad_accum),
        })
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t0),
                **{k: float(np.mean([s[k] for s in stats_buf])) for k in stats_buf[0]},
            }
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            stats_buf = []
        if step % 100 == 0:
            model.save_pretrained(out / f"checkpoint-{step}", selected_adapters=["default"])
    model.save_pretrained(out / "adapter", selected_adapters=["default"])
    print("saved", out / "adapter")


if __name__ == "__main__":
    main()

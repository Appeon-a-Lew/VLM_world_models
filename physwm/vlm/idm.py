"""Paper-faithful Inverse Dynamics Verifier & Best-of-K Reranker (Qiu et al., 2025).

Trains a separate LoRA inverse-dynamics model p_phi(action | I_0, S_0, delta_S_1) that
scores candidate future trajectories sampled from a forward VLM by the exact teacher-forced
log-likelihood of the requested action string, then selects the highest-scoring candidate.

    # Train standalone IDM verifier
    python -m physwm.vlm.idm train --config configs/sft_qwen3vl2b.yaml \
        --data $WM/data_v2 --train-split train --out $WM/runs/idm_verifier

    # Rerank K=8 candidate futures sampled by infer.py --num-samples 8
    python -m physwm.vlm.idm rerank --data $WM/data_v2 --splits val_cf val_ood_forces \
        --candidates $WM/runs/rollout/pred_k8.jsonl --lora $WM/runs/idm_verifier/adapter \
        --out $WM/runs/idm_rerank/pred.jsonl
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from physwm import geometry as G
from physwm.eval.metrics import load_predictions
from physwm.schema import Episode, load_split
from physwm.vlm.prompts import EGO_FRAME, build_messages, input_images


def _state_summary_from_gt(ep: Episode) -> dict:
    p0 = np.asarray([s.pos for s in ep.state_at(0.0)], dtype=float)
    p1 = np.asarray([s.pos for s in ep.state_at(1.0)], dtype=float)
    deltas = G.world_delta_to_ego(p1 - p0, ep.camera.cam2world)
    st1 = ep.state_at(1.0)
    return {
        "objects": [
            {
                "label": o.name,
                "delta": [round(float(v), 3) for v in deltas[i]],
                "on_table": bool(st1[i].on_table),
                "toppled": bool(st1[i].toppled),
            }
            for i, o in enumerate(ep.objects)
        ]
    }


def _state_summary_from_candidate(ep: Episode, cand: dict) -> dict | None:
    """Convert a parsed forward candidate record into the same upright summary format."""
    if not cand.get("parsed"):
        return None
    p0_cam = G.world_to_cam([s.pos for s in ep.state_at(0.0)], ep.camera.cam2world)
    deltas_map = cand.get("delta_ego") or {}
    objs_map = cand.get("objects") or {}
    ot_map = cand.get("on_table") or {}
    tp_map = cand.get("toppled") or {}
    rows = []
    for i, o in enumerate(ep.objects):
        k = str(o.id)
        if deltas_map.get(k) is not None:
            d_ego = np.asarray(deltas_map[k], dtype=float)
        elif objs_map.get(k) is not None:
            p1_cam = np.asarray(objs_map[k], dtype=float)
            d_ego = G.cam_delta_to_ego(p1_cam - p0_cam[i], ep.camera.cam2world)
        else:
            return None
        rows.append({
            "label": o.name,
            "delta": [round(float(v), 3) for v in d_ego],
            "on_table": bool(ot_map[k]) if ot_map.get(k) is not None else True,
            "toppled": bool(tp_map[k]) if tp_map.get(k) is not None else False,
        })
    return {"objects": rows}


def idm_prompt_text(ep: Episode, outcome_summary: dict) -> str:
    names = ", ".join(o.name for o in ep.objects)
    return (
        f"A camera looks at objects on a table. {EGO_FRAME}\n"
        f"Objects: {names}.\n"
        f"Observed outcome at t = 1.0 s: {json.dumps(outcome_summary)}\n"
        "Infer the exact physical action that caused this outcome."
    )


class IDMDataset(Dataset):
    def __init__(self, items: list[tuple[Path, Episode]]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d, ep = self.items[i]
        images = input_images(d, ep, frames=(0,), views=(0,))
        summary = _state_summary_from_gt(ep)
        return {"messages": build_messages(idm_prompt_text(ep, summary), images, ep.action.text)}


class _IDMCollator:
    def __init__(self, processor):
        self.processor = processor
        self.header = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _answer_start(self, ids: list[int]) -> int:
        h = self.header
        for s in range(len(ids) - len(h), -1, -1):
            if ids[s:s + len(h)] == h:
                return s + len(h)
        raise ValueError("assistant header not found")

    def __call__(self, batch):
        enc = self.processor.apply_chat_template(
            [b["messages"] for b in batch], tokenize=True, return_dict=True,
            return_tensors="pt", processor_kwargs={"padding": True},
        )
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for r in range(labels.shape[0]):
            labels[r, : self._answer_start(enc["input_ids"][r].tolist())] = -100
        enc["labels"] = labels
        return enc


@torch.inference_mode()
def score_action_logprob(model, processor, images, ep: Episode, cand: dict) -> float:
    """Mean per-token log-likelihood of ``ep.action.text`` under the IDM verifier."""
    summary = _state_summary_from_candidate(ep, cand)
    if summary is None:
        return -1e9
    msgs = build_messages(idm_prompt_text(ep, summary), images, ep.action.text)
    enc = processor.apply_chat_template(
        [msgs], tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    header = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    ids = enc["input_ids"][0].tolist()
    start = next(
        s + len(header) for s in range(len(ids) - len(header), -1, -1)
        if ids[s:s + len(header)] == header
    )
    out = model(**enc)
    logits = out.logits[:, :-1, :].float()
    targets = enc["input_ids"][:, 1:]
    log_probs = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(targets, dtype=torch.bool)
    mask[:, max(start - 1, 0):] = True
    n_tok = int(mask.sum().item())
    return float((log_probs[mask].sum() / max(n_tok, 1)).item())


def cmd_train(args):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

    items = load_split(args.data, args.train_split)[: args.limit]
    processor = AutoProcessor.from_pretrained(cfg["model"])
    processor.tokenizer.padding_side = "right"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda",
    )
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lcfg = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], task_type="CAUSAL_LM",
    ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    ds = IDMDataset(items)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                    num_workers=cfg.get("num_workers", 4), collate_fn=_IDMCollator(processor),
                    drop_last=len(ds) >= cfg["batch_size"])
    accum = cfg["grad_accum"]
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    total_steps = args.max_steps or max(1, math.ceil(len(dl) * epochs / accum))
    warmup = int(cfg.get("warmup_frac", 0.03) * total_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )
    (out / "config.json").write_text(json.dumps({**cfg, "task": "idm_verifier", "seed": seed}, indent=1))
    model.train()
    step = micro = 0
    running = []
    t0 = time.time()
    while step < total_steps:
        for batch in dl:
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accum
            loss.backward()
            running.append(loss.item() * accum)
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total_steps:
                print(json.dumps({"step": step, "loss": float(np.mean(running)), "elapsed_s": round(time.time() - t0)}), flush=True)
                running = []
            if step >= total_steps:
                break
    model.save_pretrained(out / "adapter")
    print("saved", out / "adapter")


def cmd_rerank(args):
    from physwm.vlm.infer import load_model

    episodes = {ep.episode_id: (d, ep) for sp in args.splits for d, ep in load_split(args.data, sp)}
    preds = load_predictions(args.candidates)
    model, processor = load_model(args.model, args.lora)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for rec in tqdm(preds, desc="idm-rerank"):
            if rec.get("task") != "B" or rec["episode_id"] not in episodes or not rec.get("candidates"):
                f.write(json.dumps(rec) + "\n")
                continue
            d, ep = episodes[rec["episode_id"]]
            images = input_images(d, ep, frames=(0,), views=(0,))
            scores = [score_action_logprob(model, processor, images, ep, c) for c in rec["candidates"]]
            best_idx = int(np.argmax(scores))
            best = dict(rec["candidates"][best_idx])
            best["idm_scores"] = scores
            best["idm_selected"] = best_idx
            f.write(json.dumps(best) + "\n")
    print("wrote", out_path)


def aggregate_candidates(ep: Episode, candidates: list[dict], mode: str = "mean") -> dict:
    """Self-consistency control over K stochastic candidates (unweighted mean/median 3D centre
    + majority-vote discrete outcomes), isolating IDM verifier skill from sampling diversity.
    """
    valid = [c for c in candidates if c.get("parsed")]
    if not valid:
        return dict(candidates[0])
    reducer = np.mean if mode == "mean" else np.median
    objects: dict[str, list[float] | None] = {}
    extents: dict[str, list[float] | None] = {}
    on_table: dict[str, bool | None] = {}
    toppled: dict[str, bool | None] = {}
    for o in ep.objects:
        k = str(o.id)
        pts = [np.asarray(c["objects"][k], float) for c in valid
               if (c.get("objects") or {}).get(k) is not None]
        objects[k] = reducer(pts, axis=0).tolist() if pts else None
        exts = [np.asarray(c["extents"][k], float) for c in valid
                if (c.get("extents") or {}).get(k) is not None]
        extents[k] = reducer(exts, axis=0).tolist() if exts else None
        ots = [bool(c["on_table"][k]) for c in valid
               if (c.get("on_table") or {}).get(k) is not None]
        on_table[k] = (sum(ots) * 2 >= len(ots)) if ots else None
        tps = [bool(c["toppled"][k]) for c in valid
               if (c.get("toppled") or {}).get(k) is not None]
        toppled[k] = (sum(tps) * 2 >= len(tps)) if tps else None
    out = dict(valid[0])
    out.update(objects=objects, extents=extents, on_table=on_table, toppled=toppled,
               parsed=any(v is not None for v in objects.values()),
               aggregation=mode, n_valid_candidates=len(valid))
    return out


def cmd_aggregate(args):
    episodes = {ep.episode_id: ep for sp in args.splits for _, ep in load_split(args.data, sp)}
    preds = load_predictions(args.candidates)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for rec in preds:
            if rec.get("task") != "B" or rec["episode_id"] not in episodes or not rec.get("candidates"):
                f.write(json.dumps(rec) + "\n")
                continue
            ep = episodes[rec["episode_id"]]
            f.write(json.dumps(aggregate_candidates(ep, rec["candidates"], mode=args.mode)) + "\n")
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser(description="Inverse Dynamics Verifier & Best-of-K Reranker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--config", required=True)
    tr.add_argument("--data", required=True)
    tr.add_argument("--train-split", default="train")
    tr.add_argument("--out", required=True)
    tr.add_argument("--epochs", type=float, default=None)
    tr.add_argument("--max-steps", type=int, default=None)
    tr.add_argument("--limit", type=int, default=None)
    tr.add_argument("--seed", type=int, default=None)

    rr = sub.add_parser("rerank")
    rr.add_argument("--data", required=True)
    rr.add_argument("--splits", nargs="+", required=True)
    rr.add_argument("--candidates", required=True)
    rr.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    rr.add_argument("--lora", required=True)
    rr.add_argument("--out", required=True)

    ag = sub.add_parser("aggregate")
    ag.add_argument("--data", required=True)
    ag.add_argument("--splits", nargs="+", required=True)
    ag.add_argument("--candidates", required=True)
    ag.add_argument("--mode", choices=("mean", "median"), default="mean")
    ag.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "rerank":
        cmd_rerank(args)
    else:
        cmd_aggregate(args)


if __name__ == "__main__":
    main()

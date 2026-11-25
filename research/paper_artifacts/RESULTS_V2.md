# PhysWM v2 Complete Experimental Summary

## 1. All Completed Runs — OOD Skill (%) & Topple F1

| Run | ID Skill (L2) | Objects Skill | Forces Skill (F1) | Config Skill | Tilt Skill (F1) |
|---|---:|---:|---:|---:|---:|
| action_causal_mixed_s0 | +30.7% (0.166m) | +28.5% | +36.8% (0.41) | +4.6% | +12.3% (0.08) |
| action_causal_mixed_s1 | +34.0% (0.158m) | +31.5% | +30.4% (0.36) | +3.8% | +17.7% (0.12) |
| action_causal_mixed_s2 | +30.3% (0.167m) | +26.5% | +30.7% (0.35) | +6.6% | +10.9% (0.05) |
| action_causal_s0 | -0.9% (0.241m) | -2.8% | +28.2% (0.48) | -73.8% | +3.5% (0.10) |
| action_cf_grpo_mixed_s0 | +38.2% (0.148m) | +31.9% | +35.6% (0.51) | +6.2% | +18.3% (0.06) |
| action_cf_grpo_s0 | -0.6% (0.241m) | -3.4% | +18.9% (0.37) | -59.9% | +1.3% (0.08) |
| action_direct_pe_s0 | +50.0% (0.120m) | +48.5% | +26.0% (0.43) | +23.6% | +18.1% (0.05) |
| action_direct_s0 | +44.7% (0.132m) | +42.3% | +23.9% (0.40) | +7.8% | +18.2% (0.10) |
| action_direct_s1 | +44.2% (0.134m) | +43.6% | +25.1% (0.44) | +9.9% | +18.5% (0.07) |
| action_direct_s2 | +41.0% (0.141m) | +45.2% | +24.1% (0.42) | +9.7% | +19.4% (0.08) |
| action_grpo_s0 | +28.6% (0.171m) | +26.2% | +14.5% (0.26) | +9.0% | +13.5% (0.04) |
| action_idm_s0 | +38.8% (0.146m) | +39.5% | +35.4% (0.38) | +8.7% | +24.1% (0.19) |
| action_pcb_s0 | +41.6% (0.140m) | +33.8% | +23.7% (0.31) | +13.8% | +17.1% (0.10) |
| action_rollout_s0 | +37.0% (0.151m) | +30.4% | +19.5% (0.29) | +10.4% | +15.7% (0.09) |
| action_zeroshot_s0 | -166.2% (0.637m) | -200.5% | -61.7% (0.02) | -147.5% | -129.4% (0.00) |
| multiframe_causal_mixed_pe_s0 | +54.1% (0.110m) | +52.0% | +61.8% (0.66) | +24.3% | +41.8% (0.32) |
| multiframe_causal_mixed_s0 | +50.3% (0.119m) | +44.1% | +57.5% (0.68) | +11.3% | +34.0% (0.31) |
| multiframe_causal_mixed_s1 | +47.7% (0.125m) | +45.6% | +54.3% (0.64) | +12.8% | +34.5% (0.30) |
| multiframe_causal_mixed_s2 | +49.8% (0.120m) | +44.6% | +56.8% (0.66) | +12.7% | +34.0% (0.28) |
| multiframe_causal_s0 | +13.8% (0.206m) | +18.2% | +49.4% (0.68) | -59.7% | +30.1% (0.37) |
| multiframe_cf_grpo_mixed_s0 | +40.9% (0.141m) | +40.3% | +47.9% (0.70) | +11.7% | +34.0% (0.36) |
| multiframe_cf_grpo_s0 | +5.2% (0.227m) | +10.0% | +41.2% (0.67) | -78.4% | +22.7% (0.39) |
| multiframe_direct_s0 | +54.5% (0.109m) | +58.4% | +40.5% (0.58) | +16.1% | +46.6% (0.57) |
| multiframe_direct_s1 | +54.7% (0.108m) | +56.7% | +40.9% (0.59) | +14.7% | +44.6% (0.63) |
| multiframe_direct_s2 | +54.5% (0.109m) | +57.6% | +40.8% (0.62) | +14.4% | +45.3% (0.65) |
| multiframe_grpo_s0 | +43.0% (0.136m) | +46.1% | +23.1% (0.54) | +11.4% | +33.0% (0.67) |
| multiframe_rollout_s0 | +50.2% (0.119m) | +52.4% | +31.5% (0.42) | +13.0% | +36.5% (0.44) |

## 2. Multi-Seed Aggregation (Mean ± SD across Seeds 0, 1, 2)

| Arm | N | ID Skill | Objects Skill | Forces Skill | Config Skill | Tilt Skill |
|---|---:|---:|---:|---:|---:|---:|
| action_direct | 3 | +43.3 ± 2.0% | +43.7 ± 1.5% | +24.4 ± 0.6% | +9.2 ± 1.1% | +18.7 ± 0.6% |
| action_causal_mixed | 3 | +31.6 ± 2.0% | +28.8 ± 2.5% | +32.6 ± 3.6% | +5.0 ± 1.4% | +13.6 ± 3.6% |
| multiframe_direct | 3 | +54.6 ± 0.1% | +57.5 ± 0.9% | +40.8 ± 0.2% | +15.1 ± 0.9% | +45.5 ± 1.0% |
| multiframe_causal_mixed | 3 | +49.3 ± 1.3% | +44.8 ± 0.8% | +56.2 ± 1.7% | +12.3 ± 0.8% | +34.2 ± 0.3% |

## 3. Matched Counterfactuals (World Effect Error, m)

| Run | Reverse | Half | Double | Recolor (cm) | Elevation (cm) |
|---|---:|---:|---:|---:|---:|
| static | 0.538 | 0.222 | 0.811 | 0.00 | 0.00 |
| action_causal_mixed_s0 | 0.310 | 0.155 | 0.555 | 5.09 | 6.90 |
| action_causal_mixed_s1 | 0.332 | 0.159 | 0.654 | 4.13 | 9.45 |
| action_causal_mixed_s2 | 0.337 | 0.162 | 0.619 | 3.13 | 7.62 |
| action_causal_s0 | 0.289 | 0.145 | 0.526 | 7.33 | 8.78 |
| action_cf_grpo_mixed_s0 | 0.293 | 0.141 | 0.597 | 3.00 | 7.07 |
| action_cf_grpo_s0 | 0.346 | 0.160 | 0.681 | 3.56 | 6.86 |
| action_direct_pe_s0 | 0.277 | 0.158 | 0.711 | 3.40 | 7.34 |
| action_direct_s0 | 0.306 | 0.176 | 0.696 | 3.85 | 7.45 |
| action_direct_s1 | 0.310 | 0.168 | 0.709 | 2.91 | 7.83 |
| action_direct_s2 | 0.309 | 0.163 | 0.701 | 4.71 | 8.88 |
| action_grpo_s0 | 0.383 | 0.191 | 0.741 | 1.84 | 5.56 |
| action_idm_s0 | 0.285 | 0.150 | 0.695 | 11.05 | 14.12 |
| action_pcb_s0 | 0.290 | 0.148 | 0.707 | 3.09 | 9.73 |
| action_rollout_s0 | 0.335 | 0.172 | 0.741 | 3.58 | 7.34 |
| action_zeroshot_s0 | 0.573 | 0.248 | 0.830 | 8.55 | 48.92 |
| multiframe_causal_mixed_pe_s0 | 0.207 | 0.116 | 0.420 | 4.70 | 8.72 |
| multiframe_causal_mixed_s0 | 0.223 | 0.138 | 0.487 | 7.57 | 11.13 |
| multiframe_causal_mixed_s1 | 0.223 | 0.138 | 0.482 | 6.61 | 9.07 |
| multiframe_causal_mixed_s2 | 0.238 | 0.132 | 0.431 | 7.83 | 9.86 |
| multiframe_causal_s0 | 0.196 | 0.109 | 0.359 | 6.10 | 8.77 |
| multiframe_cf_grpo_mixed_s0 | 0.265 | 0.148 | 0.483 | 3.38 | 10.04 |
| multiframe_cf_grpo_s0 | 0.242 | 0.138 | 0.387 | 4.51 | 9.02 |
| multiframe_direct_s0 | 0.233 | 0.133 | 0.594 | 1.63 | 6.94 |
| multiframe_direct_s1 | 0.254 | 0.150 | 0.614 | 2.19 | 7.99 |
| multiframe_direct_s2 | 0.252 | 0.140 | 0.586 | 2.42 | 7.81 |
| multiframe_grpo_s0 | 0.256 | 0.143 | 0.737 | 2.43 | 7.01 |
| multiframe_rollout_s0 | 0.210 | 0.127 | 0.698 | 7.36 | 9.90 |

## 4. Shortcut-Reversed Experiment

| Run | val_id Skill (F1) | shortcut_reversed Skill (F1) | Drop (pp) |
|---|---:|---:|---:|
| shortcut_action_direct_s0 | +34.5% (0.58) | +31.9% (0.52) | -2.5 pp |
| shortcut_action_rollout_s0 | +23.7% (0.28) | +21.6% (0.17) | -2.0 pp |
| shortcut_multiframe_rollout_s0 | +43.1% (0.67) | +42.4% (0.61) | -0.6 pp |

## 5. Zero-Shot External Transfer (Stanford Physion & Real-World PhysBench)

| Model | Physion Acc (F1) | Physion Support | Physion Collide | PhysBench Real Acc | PhysBench Dyn | PhysBench Rel |
|---|---:|---:|---:|---:|---:|---:|
| action_causal_mixed_s0 | 53.7% (0.58) | 62.0% | 55.3% | 41.4% | 51.1% | 37.8% |
| action_causal_s0 | 54.8% (0.49) | 60.0% | 62.7% | 46.2% | 56.8% | 40.5% |
| action_cf_grpo_mixed_s0 | 52.9% (0.58) | 61.3% | 56.0% | 41.8% | 52.5% | 35.1% |
| action_cf_grpo_s0 | 54.1% (0.52) | 60.0% | 64.0% | 46.5% | 57.6% | 40.5% |
| action_direct_s0 | 50.2% (0.66) | 50.7% | 48.7% | 44.3% | 52.5% | 40.5% |
| action_grpo_s0 | 51.8% (0.62) | 64.0% | 56.0% | 40.7% | 49.6% | 35.1% |
| action_pcb_s0 | 52.2% (0.64) | 64.0% | 52.7% | 40.7% | 49.6% | 35.1% |
| action_rollout_s0 | 52.8% (0.61) | 66.7% | 57.3% | 41.4% | 49.6% | 35.1% |
| multiframe_causal_mixed_s0 | 50.6% (0.16) | 51.3% | 50.0% | 44.0% | 54.7% | 40.5% |
| multiframe_causal_s0 | 52.4% (0.48) | 59.3% | 62.0% | 47.6% | 58.3% | 45.9% |
| multiframe_cf_grpo_mixed_s0 | 51.2% (0.23) | 54.0% | 50.0% | 45.1% | 55.4% | 45.9% |
| multiframe_cf_grpo_s0 | 53.5% (0.52) | 64.0% | 62.7% | 48.0% | 59.0% | 45.9% |
| multiframe_direct_s0 | 53.2% (0.59) | 67.3% | 60.0% | 47.3% | 54.7% | 43.2% |
| multiframe_grpo_s0 | 52.6% (0.47) | 64.0% | 59.3% | 42.1% | 51.1% | 40.5% |
| multiframe_rollout_s0 | 51.9% (0.37) | 62.0% | 56.7% | 41.4% | 49.6% | 40.5% |
| zeroshot_base | 53.1% (0.20) | 54.0% | 61.3% | 52.7% | 65.5% | 40.5% |

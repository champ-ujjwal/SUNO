# Ablation configs

One YAML file per ablation run. Each file sets `base:` (a main config, path relative to the file) and only the
keys that change; every other key keeps the value of the base config or the defaults in `suno/config.py` and
`scripts/experiment_config.py`. The first line of each file names the paper result.

| folder | paper | varied key(s) | setting |
|---|---|---|---|
| `exemplars/` | Sec. 7.1, Fig. 3 | `discovery.num_exemplars` in {1, 2, 3, 5, 7, 10} | apple, forget apple_fruit, exemplar folder, SUNO |
| `loss_components/` | Sec. 7.2, Table 7 | `suno.lambda_t`, `suno.lambda_g` set to 0 to drop L_t / L_g | all 30 tasks, SUNO |
| `loss_weights/` | Sec. 7.3, Table 8 | `suno.lambda_f`, `suno.lambda_t`, `suno.lambda_g` (the 7 rows of Table 8) | all 30 tasks, SUNO |
| `lora_rank/` | Sec. 7.4, Table 9 | `model.lora_r` in {4, 8, 16, 32} (lora_alpha 16; Stage 1 retrained) | all 30 tasks, SUNO |
| `elbow/` | Sec. 7.5, Fig. 4 | discovery only, SSE-vs-K plot | apple, seed 0 |
| `clustering/` | Sec. 7.6, Table 10 | `discovery.method` in {kmeans_pp, birch, spectral, agglomerative_ward} | apple, forget apple_fruit, discovery only, seeds 0, 1, 2 |
| `gap_selection/` | Sec. 7.7, Table 11 | `discovery.k` (K-bar) in {2, 3, 4, 5} x `discovery.rule` in {single, gap} | apple, forget apple_fruit, SUNO |
| `imbalance/` | Sec. 7.9, Table 13 | `imbalance.n_forget` = 500, 450, ..., 100 (the retained sense keeps 500) | apple, both directions, SUNO and SUNO-P, one shared Stage-1 model |
| `backbone/` | App. D, Table D3 | `model.backbone: RN50` | bat, both directions, all methods (base: `configs/main/table4_bat.yaml`) |
| `lora_placement/` | App. E, Table E4 | `model.vision_blocks` (early = blocks 0-5, late = 6-11) or `model.vision_target_modules` ([c_fc] / [c_proj]); vision LoRA only | all 30 tasks, SUNO |

The base of every folder except `backbone/` is `configs/main/table1_homonym18k.yaml`.

```bash
python scripts/run_unlearning.py --config configs/ablations/lora_rank/r16.yaml
python scripts/table4_bat_bidirectional.py --config configs/ablations/backbone/rn50_bat.yaml   # writes tableD3.tex
```

`--print_config` prints the resolved config without starting a run, `--smoke` runs a tiny code-path test, and
`--set a.b=value` overrides any key.

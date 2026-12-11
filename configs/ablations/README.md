# Ablation configs

Each file is a small override of a main config, loaded with `suno.config.load_config(path)`:
`base:` (relative to the file) is loaded first, then the keys in the file replace it (dicts are merged
key by key). The first comment lines of every file name the paper table/appendix and the parameter that changes.
Every key that a file does not set keeps the value of the base config or of `suno.config.DEFAULTS`.

| folder | paper | varied key(s) | base |
|---|---|---|---|
| `exemplars/` | Sec. 7.1, Fig. 3 | `discovery.num_exemplars` in {1, 2, 3, 5, 7, 10} (apple, forget fruit) | table1 |
| `loss_components/` | Sec. 7.2, Table 7 | `suno.lambda_t`, `suno.lambda_g` set to 0 to drop L_t / L_g | table1 |
| `loss_weights/` | Sec. 7.3, Table 8 | `suno.lambda_f/t/g`, the 7 rows of Table 8 | table1 |
| `lora_rank/` | Sec. 7.4, Table 9 | `model.lora_r` in {4, 8, 16, 32} (alpha 16) | table1 |
| `elbow/` | Sec. 7.5, Fig. 4 | discovery only, elbow plot for apple | table1 |
| `clustering/` | Sec. 7.6, Table 10 | `discovery.method`: the 4 methods of Table 10 + the 5 other methods of `run_clustering` | table1 |
| `gap_selection/` | Sec. 7.7, Table 11 | `discovery.k` (K-bar) in {2, 3, 4, 5} x `discovery.rule` in {single, gap} | table1 |
| `imbalance/` | Sec. 7.9, Table 13 | `imbalance.n_forget` 500..100 (step 50), `imbalance.stage1_once: true` | table1 |
| `synthetic/` | App. C.1, Table C2 | CIFAR-100 ElephantAndWhale (`data.dataset`, `data.synthetic_homonym`, `stage1_objective: merge`) | table1 |
| `backbone/` | App. D, Table D3 | `model.backbone: RN50` (bat) | table4 |
| `lora_placement/` | App. E, Table E4 | `model.vision_blocks` (early / late) and `model.vision_target_modules` ([c_fc], [c_proj]; null = [c_fc, c_proj]); vision tower only, the text LoRA keeps [c_fc, c_proj] | table1 |

## Keys

Sections read by the core package (`suno.config.DEFAULTS`; key names equal the keyword arguments):

* `data.exclude_classes` (default `[bat_baseball]`), `data.image_size`, `data.mean`, `data.std`
* `model.backbone`, `model.lora_r`, `model.lora_alpha`, `model.lora_dropout`, `model.target_modules`,
  `model.vision_blocks` (`null` = all blocks, `early`, `late` or a list of block ids),
  `model.vision_target_modules` (`null` = `target_modules`; else the vision-tower LoRA modules only)
* `stage1.*`, `stage1_merge.*` (incl. `lambda_m`), `suno.*` (`epochs`, `lr`, `batch`, `lambda_f`, `lambda_t`,
  `lambda_g`, `grad_clip`)
* `discovery.method`, `discovery.num_exemplars`, `discovery.k` (`null` = elbow), `discovery.k_range`,
  `discovery.fallback_k`, `discovery.rule` (`single` | `gap`), `discovery.k_max`, `discovery.normalize_centroids`
* `seeds` (list), `paths.*` (normally taken from the `SUNO_*` environment variables)

Experiment-level keys read by the experiment scripts:

* `experiment`: run name. `output_dir`: results folder relative to `paths.output_root`
* `homonyms`: list of coarse labels. `directions`: list of forget senses (classes). For a two-sense
  homonym the other sense is the target-retain sense.
* `methods`: subset of `[ga, graddiff, kl, emmn, fisher, cliperase, suno_p, suno]`. An empty list together with
  `discovery_only: true` runs sense discovery without unlearning. `plot_elbow: true` writes the elbow plot.
* `exemplar_source`: `folder` (`$SUNO_EXEMPLAR_ROOT/<sense>/`, the first M sorted files; apple only),
  `first_train` (`<data_root>/train/<sense>/`, the first M sorted training images; RN50 bat, Table D3),
  `random_train` (M seeded random training images of the forget class; CIFAR and the non-apple senses of Table 1), `random_test` (M random clean
  forget-sense test images, `suno.discovery.sample_exemplar_indices`; used by the all-homonym runs, since only
  apple has exemplar folders)
* `imbalance.n_forget`, `imbalance.n_retain`, `imbalance.stage1_once`
* `data.dataset` (`homonym18k` | `cifar100` | `cifar100_merged`), `data.synthetic_homonym`
  (a name in `data/cifar100/synthetic_homonym.py`), `stage1_objective` (`clip` | `merge`)
* `exemplar_folder_senses`: senses that use the exemplar folder even when `exemplar_source` is `random_*`
  (the Table 1 config uses it for the two apple senses)
* `stage1_fixed_seed`: `null` (default) = one Stage-1 model per seed; an integer = one Stage-1 model trained with
  that seed and shared by every seed (the clustering configs use 0, as the original Table 10 run)
* `single_sense`, `evaluation.mode` (`accuracy` | `retrieval` | `lira` | `mia_learned`), `evaluation.precision` (`float64` | `float32`), `retrieval.*`, `lira.*`, `smoke_settings.*`:
  see `scripts/experiment_config.py`

Run any file with the shared engine, e.g.
`python scripts/run_unlearning.py --config configs/ablations/lora_rank/r16.yaml` (add `--smoke` for a code-path
test, `--print_config` to see the resolved config without starting a run).

Any key can also be overridden on the command line with `a.b=value` strings (`load_config(path, overrides)`).

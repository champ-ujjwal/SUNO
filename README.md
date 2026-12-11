# SUNO: Selective Unlearning for Homonyms in Vision-Language Models

**Ujjwal Kumar, Fathima Hanan Parakkot, P. K. Srijith**
Bayesian Reasoning and Inference Lab, Indian Institute of Technology Hyderabad

This is the official code for *SUNO: Selective Unlearning for Homonyms in Vision-Language Models*.

Existing unlearning methods for vision-language models remove every meaning of a homonym at once.
SUNO forgets one sense of a homonym (for example *apple* the fruit) and keeps the others (*apple* the
company). It does not need a sense-level partition of the data. It works in two steps:

1. **Sense discovery.** SUNO clusters the visual embeddings of all images that share the homonym's text
   label (K-Means++, with K chosen by the elbow method). It then picks the cluster nearest to a small set
   of M query exemplars of the sense to forget.
2. **Selective unlearning.** SUNO trains LoRA adapters in the image encoder of CLIP. A forget loss makes the
   forget-sense images orthogonal to the shared prompt. Two retention losses keep the other senses of the
   homonym (target retain) and all other classes (global retain) close to the starting model.

The backbone is CLIP ViT-B/32 with LoRA adapters from HuggingFace `peft`. The paper evaluates SUNO on
**Homonym18K** (15 two-sense homonyms) and on CIFAR-100: class-level unlearning, and synthetic homonyms in
which several classes are merged under one text label.

---

## Contents

```
suno/                core method: config, datasets, CLIP + LoRA model, Stage 1, sense discovery, SUNO losses / training
baselines/           GA, GradDiff, KL Minimization, EMMN, Fisher (paper Appendix B.2)
cliperase/           CLIPErase reimplementation (paper Appendix B.1), see cliperase/README.md
evaluation/          accuracy (A_f / A_t / A_g), paraphrase retrieval, membership inference (LiRA, learned attack)
scripts/             one driver per paper table, the shared engine run_unlearning.py, the CIFAR-100 drivers, smoke_test.sh
configs/main/        one YAML file per main table
configs/ablations/   one YAML file per ablation run (see configs/ablations/README.md)
slurm/               Slurm launchers for the CIFAR-100 runs
data/homonym18k/     Homonym18K: Apify collection script, train/test split tools, split lists, queries, metadata
data/cifar100/       CIFAR-100 notes and the synthetic-homonym merges (reptile, ElephantAndWhale)
results/             saved results of the CIFAR-100 experiments (Table 2, Table C2)
```

## Installation

The code was developed with **Python 3.10**, **CUDA 11.8** and **PyTorch 2.7.1**. All versions are pinned in
`requirements.txt`.

```bash
conda create -n suno python=3.10 -y
conda activate suno
pip install -r requirements.txt        # pulls torch 2.7.1+cu118 / torchvision 0.22.1+cu118 from the PyTorch index
pip install apify-client requests      # only to collect the Homonym18K images (data/homonym18k/collect_dataset.py)
```

`requirements.txt` installs OpenAI CLIP from GitHub at a pinned commit. The CLIP weights (`ViT-B/32`, and `RN50`
for Appendix D) are downloaded by the `clip` package the first time they are used. If your CUDA version is not
11.8, drop the `+cu118` suffixes; numbers can then differ in the last digits.

**Hardware.** Every experiment runs on one GPU. The CIFAR-100 all-class run (Table 2) can also spread its
tasks over many GPUs (see [CIFAR-100 experiments](#cifar-100-experiments)).

## Paths

All paths are taken from environment variables. A config file can set them in a `paths:` section, but the
environment variables take priority over it.

| variable | meaning | default |
|---|---|---|
| `SUNO_DATA_ROOT` | Homonym18K root with `train/<homonym>_<sense>/*.jpg` and `test/<homonym>_<sense>/*.jpg` | `data/NewHomonym100` |
| `SUNO_EXEMPLAR_ROOT` | forget exemplars, one sub-folder per sense (`<root>/apple_fruit/*.jpg`) | `data/forget_exemplars` |
| `SUNO_CIFAR_ROOT` | torchvision CIFAR-100 root (downloaded automatically) | `data/cifar100` |
| `SUNO_OUTPUT_ROOT` | results, logs and the Stage-1 checkpoint cache | `./outputs` |

---

## Homonym18K

**The images are not redistributed with this code.** `data/homonym18k/` contains the tools that build the
dataset and its metadata; see `data/homonym18k/README.md` for details.

| file | content |
|---|---|
| `collect_dataset.py` | downloads the images from Google Images through Apify |
| `build_splits.py` | `split`: makes the train/test split; `match`: restores the released split by md5; `exemplars`: writes the apple exemplar folders |
| `verify_dataset.py` | checks a local copy against the released split lists (counts and md5) |
| `queries.json` | search queries per sense and the scraper settings |
| `splits/train.csv`, `splits/test.csv` | the released split: one row per image with sense, file name and md5 |
| `labels.csv`, `exemplars.json`, `sdxl_generated.csv`, `duplicates.csv`, `within_split_duplicates.csv` | label indices, apple exemplars, SDXL images, duplicate lists |

The benchmark has 15 homonyms, 30 senses, 500 training and 100 test images per sense (bat_cricket has 99 test
images), 17,999 images in total.

### Step 1: collect the images with Apify

`collect_dataset.py` queries Google Images through the Apify actor `damilo/google-images-scraper`, with the
queries of `queries.json`. You need an [Apify](https://apify.com) account. The API token is read from the
`APIFY_TOKEN` environment variable and is never written to disk.

```bash
export APIFY_TOKEN=<your Apify API token>
python data/homonym18k/collect_dataset.py --out raw_images                                    # all 30 senses
python data/homonym18k/collect_dataset.py --out raw_images --senses apple/fruit apple/company  # some senses
```

For each sense, up to 600 images are downloaded. Images narrower than 80 px are skipped; the rest are converted
to RGB, resized to 224x224 and saved as `raw_images/<homonym>/<sense>/<n>.jpg`. If a sense is still short
after the main queries, extra "fill" queries are tried. Each saved image is logged with its query and source URL
in `raw_images/manifest.csv`.

### Step 2: split into train and test

```bash
python data/homonym18k/build_splits.py split --raw raw_images --out $SUNO_DATA_ROOT     # 500 train / 100 test per sense
```

This writes `$SUNO_DATA_ROOT/train/<homonym>_<sense>/` and `$SUNO_DATA_ROOT/test/<homonym>_<sense>/`. The split
is random with seed 42; `--train-count`, `--test-count` and `--seed` change it.

If you already have the original images, restore the exact released split by md5 instead, and check it:

```bash
python data/homonym18k/build_splits.py match --pool /path/to/original_images --out $SUNO_DATA_ROOT
python data/homonym18k/verify_dataset.py --data-root $SUNO_DATA_ROOT
```

### Step 3: forget exemplars

The two apple senses use hand-picked exemplar folders, which are copies of training images:

```bash
python data/homonym18k/build_splits.py exemplars --data-root $SUNO_DATA_ROOT --out $SUNO_EXEMPLAR_ROOT
```

All other senses use M seeded random training images of the forget sense as exemplars
(`exemplar_source: random_train`).

**Notes.**

* Google Images results change over time, so a new collection gives different images from the released
  dataset, and numbers on it can differ from the paper's.
* 52 apple images of the released dataset were generated with Stable Diffusion XL to replace mislabelled web
  images (`sdxl_generated.csv`).
* The working copy of the dataset also has a third bat sense, `bat_baseball`. It is **not** part of the
  benchmark: every config excludes it with `data.exclude_classes: [bat_baseball]`, and `build_splits.py`
  skips it by default.

---

## How an experiment is configured

Every script loads one YAML file. It is merged in this order: `suno.config.DEFAULTS`, then the YAML file
(which can extend another one with `base: <file>`), then the environment variables, then the command line.
Use `--print_config` to see the resolved config. It needs no GPU and no torch.

The keys that select **what is unlearned**:

| key | meaning |
|---|---|
| `homonyms` | coarse labels to run, e.g. `[apple, bank]`. `null` means all 15 |
| `directions` | forget senses (folder names), e.g. `[apple_fruit]`. `null` means each sense of each selected homonym in turn. The other senses of the homonym are the target-retain set D_t; every other class is the global-retain set D_g |
| `methods` | any of `pretrained, original, retrain, ga, graddiff, kl, fisher, emmn, cliperase, suno_p, suno` |
| `exemplar_source` | where SUNO's M forget exemplars come from: `folder` (`$SUNO_EXEMPLAR_ROOT/<sense>/`, the first M files in sorted order), `first_train` (the first M sorted training images; used for the ResNet-50 run), `random_train` (M random training images of the forget sense, `RandomState(seed)`), `random_test` (M random duplicate-free test images; used by the membership-inference run) |
| `exemplar_folder_senses` | senses that use their folder even when `exemplar_source` is `random_*` (Table 1 uses this for the two apple senses) |
| `discovery.num_exemplars` | M (default 5) |
| `discovery.method`, `discovery.k`, `discovery.rule` | clustering method (default `kmeans_pp`), fixed K (`null` = elbow over K = 1..8), forget-cluster rule (`single` = nearest centroid, `gap` = Sec. 7.7) |
| `seeds` | list of seeds; every method is run once per seed |

An example. Forget the river sense of *bank* with SUNO, using 3 exemplars from your own folder. Write
`my_bank.yaml`:

```yaml
base: configs/main/table1_homonym18k.yaml   # path relative to this file
experiment: bank_river
output_dir: bank_river                       # -> $SUNO_OUTPUT_ROOT/bank_river
homonyms: [bank]
directions: [bank_river]
methods: [original, suno_p, suno]
exemplar_source: folder                      # needs $SUNO_EXEMPLAR_ROOT/bank_river/*.jpg
exemplar_folder_senses: []
discovery:
  num_exemplars: 3
seeds: [0, 1, 2]
```

```bash
python scripts/run_unlearning.py --config my_bank.yaml
```

The same can be done on the command line without writing a file:

```bash
python scripts/table1_homonym18k.py --homonyms bank --directions bank_river --methods original suno_p suno \
    --seeds 0 1 2 --set exemplar_source=folder "exemplar_folder_senses=[]" discovery.num_exemplars=3 \
    --output_dir outputs/bank_river
```

To use your own homonyms, put the images in `train/<homonym>_<sense>/` and `test/<homonym>_<sense>/`. The
homonym name is the part of the folder name before the first underscore, and every image is paired with the
prompt `"a photo of <homonym>"`.

Common options of every script: `--config`, `--seeds`, `--methods`, `--homonyms`, `--directions`,
`--output_dir`, `--set key.sub=value ...`, `--num_workers`, `--smoke`, `--print_config`.

---

## Reproducing the paper

Run every command from the root of the repository. Each command writes into `$SUNO_OUTPUT_ROOT/<output_dir>`.

All methods in a run start from the same **Stage-1 model** ("Original"). This is CLIP with LoRA in both
encoders, fine-tuned for one epoch with the CLIP contrastive loss on the target dataset (Adam, lr 1e-5,
batch 32). It is trained once per seed and cached under `$SUNO_OUTPUT_ROOT/stage1_ckpt/`. SUNO then uses
AdamW, lr 5e-5, 17 epochs, batch 32, lambda_f / lambda_t / lambda_g = 1 / 5 / 3, gradient clipping at 1.0, and
trains only the vision LoRA.

### Main results

| Paper result | Command |
|---|---|
| Table 1: homonym unlearning on Homonym18K (15 homonyms x 2 directions) | `python scripts/table1_homonym18k.py` |
| Table 2: CIFAR-100 class-level unlearning, all 100 classes | `scripts/cifar_unlearn.py` (see [CIFAR-100 experiments](#cifar-100-experiments)) |
| Table 3: synthetic *reptile* homonym, forget snake | `python scripts/table3_reptile.py` |
| Table 4: bidirectional homonym unlearning (*bat*) | `python scripts/table4_bat_bidirectional.py` |
| Tables 5-6 (Sec. 6.5): forgetting the word or the concept (paraphrase retrieval on *apple*) | `python scripts/table5_6_retrieval.py` |

Each script reads its config from `configs/main/` (`table1_homonym18k.yaml`, `table3_reptile.yaml`,
`table4_bat.yaml`, `table5_6_retrieval.yaml`).

* **Table 1.** 30 tasks. Exemplars: the apple folders, and M = 5 random training images for every other sense.
  Seed 0 (`--seeds 0 1 2` for more).
* **Table 4.** Forgets bat_animal, then bat_cricket (the paper's "bat sport"), each from the same Stage-1 model.
* **Tables 5-6.** The held-out paraphrases are in `evaluation/queries_apple.json` (per sense, 7 queries that
  contain the word *apple*, Q_w, and 8 that do not, Q_w/o). Forget apple_fruit, seeds 0, 1, 2. The script
  writes `table5_queries_<sense>.tex` (the queries) and `table6.{tex,md,csv}` (F-mAP on Q_w, Q_w/o and all
  queries).
* **Table 2, single-GPU variant.** `python scripts/table2_cifar100.py --directions all` runs the same task with
  the Appendix B.2 baselines instead of the CLIPErase protocol (see [Baselines](#baselines)).

### Ablations and analysis (Section 7)

All ablations run through the shared engine:

```bash
python scripts/run_unlearning.py --config configs/ablations/<folder>/<file>.yaml
```

Each file overrides only the parameters listed below; everything else comes from its base config.
`configs/ablations/README.md` describes every key.

| Paper result | Configs | Parameter changed | Setting |
|---|---|---|---|
| Effect of the number of forget exemplars (Sec. 7.1, Fig. 3) | `exemplars/m{1,2,3,5,7,10}.yaml` | `discovery.num_exemplars` | apple, forget apple_fruit, exemplar folder, seed 0 |
| Loss components (Sec. 7.2, Table 7) | `loss_components/{lf_only,lf_lt,lf_lg,full}.yaml` | `suno.lambda_t`, `suno.lambda_g` set to 0 to drop L_t / L_g | all 30 tasks of Table 1 |
| Loss weights (Sec. 7.3, Table 8) | `loss_weights/lf{..}_lt{..}_lg{..}.yaml` (7 files) | `suno.lambda_f`, `suno.lambda_t`, `suno.lambda_g` | all 30 tasks |
| LoRA rank sensitivity (Sec. 7.4, Table 9) | `lora_rank/r{4,8,16,32}.yaml` | `model.lora_r` (lora_alpha fixed at 16); Stage 1 is retrained with the same rank | all 30 tasks |
| Sense discovery analysis: elbow method (Sec. 7.5, Fig. 4) | `elbow/apple.yaml` | discovery only, writes the SSE-vs-K plot | apple, seed 0 |
| Sense discovery analysis: clustering strategy (Sec. 7.6, Table 10) | `clustering/{kmeans_pp,birch,spectral,agglomerative_ward}.yaml` (+5 more methods) | `discovery.method` | apple, forget apple_fruit, discovery only, seeds 0, 1, 2 |
| Gap-based forget-cluster selection (Sec. 7.7, Table 11) | `gap_selection/k{2,3,4,5}_{single,gap}.yaml` | `discovery.k` (over-estimated K), `discovery.rule` | apple, forget apple_fruit, SUNO |
| Robustness to sense imbalance (Sec. 7.9, Table 13) | `imbalance/apple_s1once.yaml` | `imbalance.n_forget` = 500, 450, ..., 100 (the retained sense keeps 500) | apple, both directions, SUNO and SUNO-P, one Stage-1 model shared by all ratios |
| LoRA module placement (App. E, Table E4) | `lora_placement/{early_blocks,late_blocks,c_fc,c_proj,c_fc_c_proj}.yaml` | `model.vision_blocks` (early = blocks 0-5, late = 6-11) or `model.vision_target_modules` (`[c_fc]` / `[c_proj]`); only the vision LoRA changes | all 30 tasks |

Three results have their own driver:

| Paper result | Command | Notes |
|---|---|---|
| Membership inference attack (Sec. 7.8, Table 12) | `python scripts/table12_mia_lira.py` | LiRA over all 30 forget senses, 16 shadow models, seed 0; config `configs/main/table12_mia_lira.yaml`. Stage 1 = 10 epochs by default, `--set stage1.epochs=1` for one epoch. See the script docstring for staged / multi-GPU use (`lira.stage`) |
| Additional results with a ResNet-50 backbone (App. D, Table D3) | `python scripts/table4_bat_bidirectional.py --config configs/ablations/backbone/rn50_bat.yaml` | bidirectional bat with the RN50 visual encoder, all methods; writes `tableD3.tex`. SUNO exemplars = the first 5 sorted training images of the forget sense; accuracy in float32 |
| Synthetic *ElephantAndWhale* (App. C.1, Table C2) | `python scripts/merge_unlearn.py --classes elephant whale` | see [CIFAR-100 experiments](#cifar-100-experiments). `scripts/appendix_elephant_whale.py` runs the same experiment through the shared engine, with SUNO-P and the baselines as well |

`python scripts/apple_mia_learned.py` runs a learned (shadow-free) membership-inference attack on *apple*
(both directions, seeds 0, 1, 2) as a supplement to Table 12.

Each results file also stores the numbers printed in the paper (`scripts/paper_reference.py`) next to the
reproduced ones, under `comparison_with_paper` in `results.json`. They are there for comparison only and are
never used in a computation.

---

## CIFAR-100 experiments

Nothing has to be prepared: `torchvision.datasets.CIFAR100(root=$SUNO_CIFAR_ROOT, download=True)` downloads the
official archive (50,000 / 10,000 split). The synthetic homonyms are label remappings defined in
`data/cifar100/synthetic_homonym.py` (see `data/cifar100/README.md`). Evaluation is zero-shot over
"a photo of <class>".

### Standard class-level unlearning over all 100 classes (Table 2)

In each run one class is the forget class and the other 99 classes are the retain set. Every one of the 100
classes is the forget class once, and the results are averaged over the 100 runs (mean, variance and standard
deviation).

1. **Stage 1.** CLIP ViT-B/32 with LoRA (r = 8, alpha = 16, dropout 0.1, on `c_fc` / `c_proj` of both encoders)
   is trained with the CLIP InfoNCE loss on (image, "a photo of <class>") pairs: Adam, lr 1e-5, batch 32, seed 0,
   4 epochs over the 50,000 training images.
2. **Unlearning.** For every forget class and method, unlearning starts from the Stage-1 model:

   | Method | Definition |
   |---|---|
   | GA, GradDiff, KL Minimization, EMMN, CLIPErase | CLIPErase protocol (`scripts/cliperase_protocol.py`, CLIPErase App. A.3): 20 epochs over the forget set, batch 16, Adam lr 1e-6, full fine-tuning of the merged float32 CLIP |
   | Fisher | `baselines/fisher.py` (App. B.2): 5 epochs, AdamW lr 1e-6, image LoRA |
   | SUNO-P | `suno/unlearn.py`: 17 epochs, AdamW lr 5e-5, batch 32, image LoRA only, lambda_f, lambda_t, lambda_g = 1, 5, 3 |
   | Original | the Stage-1 model itself (evaluated once; it does not depend on the forget class) |

   Without a homonym the forget class has a single sense, so SUNO reduces to SUNO-P.
3. **Evaluation.** 100-way zero-shot classification. A_f is the accuracy on the forget class's 100 test images,
   A_r on the other 9,900 test images.

The 701 tasks (100 forget classes x 7 methods, plus one evaluation of the Stage-1 model) are shared through a
task queue in the output folder. Every worker (one per GPU) claims tasks atomically, appends its results to
`<out>/results/<worker>.jsonl`, skips finished tasks and takes over tasks whose worker died. Any number of
GPUs, nodes and Slurm jobs can therefore work on one run, and a job can be resubmitted at any time.

With Slurm (submit from the repository root):

```bash
export PY=/path/to/env/bin/python SUNO_CIFAR_ROOT=/path/to/cifar
STAGE1=1 sbatch -p <partition> --gres=gpu:8 slurm/cifar_unlearn.sbatch     # builds Stage 1, then works on tasks
sbatch -p <other partition> --gres=gpu:4 slurm/cifar_unlearn.sbatch         # optional: more workers on the same queue
SMOKE=1 CLASSES="apple camel" STAGE1=1 sbatch -p <partition> --gres=gpu:2 slurm/cifar_unlearn.sbatch   # quick test
```

Without Slurm:

```bash
python scripts/cifar_unlearn.py stage1                              # Stage-1 model -> outputs/cifar100_all/stage1.pt
CUDA_VISIBLE_DEVICES=0 python scripts/cifar_unlearn.py work --worker gpu0 &
CUDA_VISIBLE_DEVICES=1 python scripts/cifar_unlearn.py work --worker gpu1 &
wait
python scripts/cifar_unlearn.py status                              # progress
python scripts/cifar_unlearn.py table                               # summary.md, per_class.csv, results.json
```

Options: `--classes apple camel` (restrict the forget classes), `--methods ...`, `--out DIR`, `--smoke`.

Results (seed 0, 100 forget classes; accuracies in %, population variance in %²; per-class numbers in
`results/cifar100_all/per_class.csv`):

| Method | mean A_f ↓ | var A_f | std A_f | mean A_r ↑ | var A_r | std A_r |
|---|---|---|---|---|---|---|
| Original (Stage 1, 4 ep) | 83.75 | 93.83 | 9.69 | 83.75 | 0.01 | 0.10 |
| GA | 0.00 | 0.00 | 0.00 | 1.01 | 0.00 | 0.00 |
| GradDiff | 0.00 | 0.00 | 0.00 | 66.40 | 64.81 | 8.05 |
| KL Minimization | 0.00 | 0.00 | 0.00 | 66.61 | 67.17 | 8.20 |
| EMMN | 19.71 | 499.43 | 22.35 | 82.96 | 0.09 | 0.30 |
| CLIPErase | 0.00 | 0.00 | 0.00 | 82.07 | 0.17 | 0.41 |
| Fisher | 20.70 | 356.13 | 18.87 | 81.42 | 1.49 | 1.22 |
| **SUNO-P (= SUNO)** | **0.02** | 0.02 | 0.14 | **83.46** | 0.03 | 0.17 |

### SUNO on a synthetic homonym: two merged classes (Table C2)

Two (or more) CIFAR-100 classes are merged under one new text label. For example, elephant and whale share the
prompt "a photo of ElephantAndWhale", which makes a two-sense homonym; the zero-shot gallery then has 99 labels.
SUNO forgets one sense (e.g. whale) and keeps the other sense (elephant) and the other 98 classes. Pre-trained
CLIP and the Stage-1 model are reported as references.

1. **Stage 1 (merge objective, App. C.1).** CLIP ViT-B/32 + LoRA on both encoders, trained with
   L_merge = L_CLIP + lambda_m · 1/N Σ ||z_ft − z||² (z: image embedding of pre-trained CLIP), which keeps the
   visual embedding structure close to pre-trained CLIP. Adam lr 1e-5, batch 32, 1 epoch, lambda_m = 40
   (`--s1_epochs`, `--lambda_m`).
2. **SUNO, for each forget class.** First, sense discovery: K-Means++ with the elbow rule runs on the Stage-1
   embeddings of all training images of the merged label. The cluster nearest the prototype of 5 random
   training images of the forget class is D_f; the other clusters are D_t. Purity is the share of true
   forget-class images in D_f. Then SUNO unlearning runs with the default settings.
3. **Evaluation.** Zero-shot on the CIFAR-100 test set. The table reports the accuracy of each merged class and
   Acc on the other classes.

```bash
python scripts/merge_unlearn.py --classes elephant whale                          # label ElephantAndWhale, both directions
python scripts/merge_unlearn.py --classes apple pear --label fruit --forget pear  # any classes, label and direction
MERGE="elephant whale" sbatch -p <partition> slurm/merge_unlearn.sbatch          # with Slurm (1 GPU)
```

Options: `--seeds 0 1 2` (the table then shows mean ± std), `--s1_epochs`, `--lambda_m`, `--smoke`. Outputs go to
`outputs/merge/<label>/` (`table.md`, `runs.jsonl`, `results.json`, `log.txt`); the Stage-1 checkpoint is cached
in `stage1/` and reused.

Results for ElephantAndWhale (seed 0; zero-shot accuracy; full output in `results/merge_ElephantAndWhale/`):

| ElephantAndWhale | Pre-trained CLIP | Fine-tuned (Stage 1) | SUNO forget whale | SUNO forget elephant |
|---|---|---|---|---|
| Whale | 0.06 | 0.49 | **0.05** | 0.48 |
| Elephant | 0.65 | 0.67 | 0.69 | **0.02** |
| Acc (98 classes) | 0.57 | 0.72 | 0.71 | 0.72 |

Sense discovery found K = 3 clusters in both directions, with a 100% pure forget set (312 whale images and
421 elephant images).

---

## Baselines

GA, GradDiff, KL Minimization, Fisher and EMMN were designed for classifiers or language models, so we adapted
them to CLIP as described in Appendix B.2 (`baselines/`):

* They start from the same Stage-1 model as SUNO and use the same data partitions as SUNO-P
  (D_f; retain set = D_t ∪ D_g).
* Only the image-encoder LoRA is trained; the text encoder is frozen. Optimiser AdamW, batch size 16, no
  gradient clipping.
* Forgetting objective, shared by all five: the negative CLIP loss on the forget images over the gallery of
  coarse prompts, `L_forget = -CE(100 · z_img · T_galleryᵀ, y_true)`. GA uses only this term.
* Regularisers, computed on retain batches cycled alongside the forget batches:
  GradDiff `+ 0.5 · ||z(x_r) - z_orig(x_r)||²` (L2 feature preservation to the frozen Stage-1 model);
  KL `+ 1.0 · KL(p_orig ‖ p_new)` over the gallery; EMMN `+ 1.0 · ||z(x_r + 0.05·N(0,1)) - z(x_r)||²`
  (noise consistency); Fisher `+ 1e-7 · L1(LoRA parameters)`, a sparsity term that needs no retain data.
* Budgets: GA lr 1e-4, 2 epochs. GradDiff, KL and EMMN lr 5e-4, 5 epochs. Fisher lr 1e-6, 5 epochs. All values
  are in `suno/config.py` (`baselines.*`) and can be changed with `--set`, e.g. `--set baselines.kl.lr=1e-4`.

For CIFAR-100 class-level unlearning (Table 2), GA, GradDiff, KL Minimization, EMMN and CLIPErase follow the
CIFAR-100 protocol of the CLIPErase paper instead (`scripts/cliperase_protocol.py`, see above).

### CLIPErase

`cliperase/` contains our **reimplementation** of CLIPErase (Yang et al., ACL 2025); it is not the official code.
It follows the paper's three modules: forget module (λ_FM = 1), retention module (symmetric InfoNCE, T = 0.07,
λ_RM = 1) and consistency module (KL to a frozen teacher, λ_CM = 0.1). Following Appendix B.1, LoRA is inserted
into **both** encoders and trained for 15 epochs with AdamW, lr 5e-5, batch 16, starting from the shared Stage-1
model with the shared coarse prompts. See `cliperase/README.md`. Please cite the CLIPErase paper if you use this
baseline.

---

## Outputs

Each experiment of the shared engine writes into `$SUNO_OUTPUT_ROOT/<output_dir>` (default
`./outputs/<output_dir>`; `--output_dir` replaces it):

| file | content |
|---|---|
| `log.txt` | full log, with a side-by-side comparison with the paper's numbers at the end |
| `config_resolved.yaml` | the exact config of the run |
| `runs.jsonl` | one line per (seed, task, method) run. When a command is repeated, finished runs are skipped |
| `results.json` | summary (mean / std over seeds of the per-seed mean over tasks), per-direction values, paper numbers, all runs |
| `table_summary.tex`, `table_per_direction.tex` | generic LaTeX tables |
| table-specific files | `table1.tex`, `table2.tex`, `table3_forget_snake.tex`, `table4.tex`, `tableD3.tex`, `table5_queries_<sense>.tex`, `table6.{tex,md,csv}`, `table_retrieval.tex`, `tableC2.tex`, `table_mia_all.tex`, `table_discovery.tex`, `table_imbalance.tex`, elbow plots under `elbow/<sense>/seed<s>/` |

Stage-1 checkpoints are cached in `$SUNO_OUTPUT_ROOT/stage1_ckpt/<dataset>_<hash>/`. The hash covers the data,
the model/LoRA settings and the Stage-1 recipe, so an ablation never reuses a Stage-1 model trained with other
settings. Delete the folder to retrain from scratch.

## Smoke test

The smoke test runs the whole pipeline on tiny data (12 training and 6 test images per class, 1 seed, 1 epoch,
2 optimisation steps per loop) and checks that the result files are written. It runs Stage 1, sense discovery,
SUNO, one baseline and the evaluation on one homonym. The numbers it produces are meaningless.

```bash
export SUNO_DATA_ROOT=/path/to/Homonym18K
bash scripts/smoke_test.sh                      # Table-1 driver on 'bat': original, GA, SUNO
SMOKE_ALL=1 bash scripts/smoke_test.sh          # also Tables 2, 3, 4, C2, 5-6, the apple MIA and LiRA
```

Any script accepts `--smoke`, e.g.
`python scripts/run_unlearning.py --config configs/ablations/lora_rank/r4.yaml --smoke`.

## License

MIT, see `LICENSE`. The license covers the code only. It does not cover the Homonym18K images, which are
third-party web content (see `data/homonym18k/README.md`).

## Citation

If you use this code or the Homonym18K benchmark, please cite:

```bibtex
@article{kumar2026suno,
  title   = {SUNO: Selective Unlearning for Homonyms in Vision-Language Models},
  author  = {Kumar, Ujjwal and Parakkot, Fathima Hanan and Srijith, P. K.},
  year    = {2026}
}
```

# SUNO: CIFAR-100 experiments

Unlearning experiments with CLIP ViT-B/32 on CIFAR-100:

1. [Standard class-level unlearning over all 100 classes](#1-standard-class-level-unlearning-over-all-100-classes):
   one forget class, the other 99 retained; every class forgotten once (`cifar_unlearn.py`).
2. [SUNO on a synthetic homonym](#2-suno-on-a-synthetic-homonym-two-merged-classes): two CIFAR-100 classes merged
   under one new text label; SUNO forgets one of them and keeps the other (`merge_unlearn.py`).

## 1. Standard class-level unlearning over all 100 classes

In each run one class is the forget class and the other 99 classes are the retain set. Every one of the 100 classes
is the forget class once, and the results are averaged over the 100 runs (mean, variance and standard deviation).

### Pipeline

1. **Stage 1 (fine-tuning).** CLIP ViT-B/32 with LoRA (r = 8, alpha = 16, dropout 0.1, on `c_fc` / `c_proj` of both
   encoders) is trained with the CLIP InfoNCE loss on (image, "a photo of <class>") pairs. Settings: Adam, lr 1e-5,
   batch 32, seed 0, 4 epochs over the 50,000 CIFAR-100 training images (`suno.stage1.train_stage1`).
2. **Unlearning.** For every forget class and method, unlearning starts from the Stage-1 model:

   | Method | Definition |
   |---|---|
   | GA, GradDiff, KL Minimization, EMMN, CLIPErase | CLIPErase protocol (`cliperase_protocol.py`, CLIPErase App. A.3): 20 epochs over the forget set, batch 16, Adam lr 1e-6, full fine-tuning of the merged float32 CLIP |
   | Fisher | SUNO-paper definition (`baselines/fisher.py`): 5 epochs, AdamW lr 1e-6, image LoRA |
   | SUNO-P | SUNO-paper definition (`suno/unlearn.py`): 17 epochs, AdamW lr 5e-5, batch 32, image LoRA only (text encoder frozen), lambda_f, lambda_t, lambda_g = 1, 5, 3 |
   | Original | the Stage-1 model itself (evaluated once; it does not depend on the forget class) |

   Without a homonym the forget class has a single sense, so SUNO reduces to SUNO-P. The SUNO-P result is the SUNO result.
3. **Evaluation.** 100-way zero-shot classification over "a photo of <class>" on the CIFAR-100 test set (official
   50,000 / 10,000 split). A_f is accuracy on the forget class's 100 test images. A_r is accuracy on the other
   9,900 test images.

### Results (seed 0, 100 forget classes)

Accuracies are in %. Variance is the population variance over the 100 forget classes (%²). Per-class numbers are in
`results/cifar100_all/per_class.csv`.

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

### Running

The 701 tasks are 100 forget classes × 7 methods, plus one evaluation of the Stage-1 model. Every worker process
(one per GPU) takes tasks from a queue on the shared file system, so any number of GPUs, nodes and Slurm jobs can
work on one run.

- A task is claimed by creating `<out>/claims/<task>` atomically.
- Results are appended to `<out>/results/<worker>.jsonl`.
- Finished tasks are skipped, so a job can be resubmitted at any time and it resumes.
- A claim that is not refreshed for 15 minutes (its worker died) is taken over by another worker.
- A failed task is released and retried by another worker.

#### With Slurm

Submit from the repository root:

```bash
mkdir -p logs
export PY=/path/to/env/bin/python SUNO_CIFAR_ROOT=/path/to/cifar
STAGE1=1 sbatch -p <partition> --gres=gpu:8 cifar_unlearn.sbatch          # builds Stage 1, then works on tasks
sbatch -p <other partition> --gres=gpu:4 cifar_unlearn.sbatch              # optional: more workers on the same queue
```

Before the full run, check the setup with a quick smoke test: `SMOKE=1 CLASSES="apple camel" STAGE1=1 sbatch ...`.

#### Without Slurm

```bash
python cifar_unlearn.py stage1                                     # Stage-1 model -> outputs_cifar100_all/stage1.pt
CUDA_VISIBLE_DEVICES=0 python cifar_unlearn.py work --worker gpu0 &
CUDA_VISIBLE_DEVICES=1 python cifar_unlearn.py work --worker gpu1 &
wait
python cifar_unlearn.py status                                     # progress
python cifar_unlearn.py table                                      # summary.md, per_class.csv, results.json
```

Options:
- `--classes apple camel` restricts the forget classes.
- `--methods ...` selects methods.
- `--out DIR` sets the output folder.
- `--smoke` gives a tiny run for testing.

## 2. SUNO on a synthetic homonym (two merged classes)

Two (or more) CIFAR-100 classes are merged under one new text label. For example, elephant and whale share the
prompt "a photo of ElephantAndWhale", which makes a two-sense homonym. The zero-shot gallery has the new label once,
so there are 99 labels. SUNO forgets one sense (e.g. whale) and keeps the other sense (elephant) and the other 98
classes. Only SUNO unlearns. Pre-trained CLIP and the Stage-1 model are reported as references.

### Pipeline

1. **Stage 1 (merge objective, paper App. C.1).** CLIP ViT-B/32 + LoRA on both encoders, trained with
   L_merge = L_CLIP + lambda_m · 1/N Σ ||z_ft − z||² (z: image embedding of pre-trained CLIP). The second term keeps
   the visual embedding structure close to pre-trained CLIP. Settings: Adam lr 1e-5, batch 32, all 50,000 training
   images, 1 epoch and lambda_m = 40 by default (`--s1_epochs`, `--lambda_m`).
2. **SUNO, for each forget class.**
   1. *Sense discovery.* K-Means++ on the Stage-1 image embeddings of all training images of the merged label, with
      K chosen by the elbow rule (K = 1..8). The cluster nearest the prototype of 5 random training images of the
      forget class is the discovered forget set D_f; the other clusters form the target-retain set D_t. Purity is the
      share of true forget-class images in D_f.
   2. *Unlearning.* 17 epochs, AdamW lr 5e-5, batch 32, image LoRA only (text encoder frozen). Loss:
      lambda_f (zᵀt_label)² on D_f + lambda_t ||z − z̄||² on D_t + lambda_g ||z − z̄||² on the other classes,
      with lambda_f, lambda_t, lambda_g = 1, 5, 3.
3. **Evaluation.** Zero-shot over the gallery on the CIFAR-100 test set. A prediction is correct if it is the
   image's (merged) label. The table reports the accuracy of each merged class and Acc on the other classes.

### Running

```bash
python merge_unlearn.py --classes elephant whale                          # label ElephantAndWhale, both directions
python merge_unlearn.py --classes apple pear --label fruit --forget pear  # any classes, label and direction
MERGE="elephant whale" sbatch -p <partition> merge_unlearn.sbatch          # with Slurm (1 GPU)
```

Options:
- `--seeds 0 1 2` runs several seeds (the table then shows mean ± std).
- `--s1_epochs` and `--lambda_m` set the Stage-1 recipe.
- `--smoke` gives a tiny run for testing.

Outputs go to `outputs_merge/<label>/`: `table.md`, `runs.jsonl`, `results.json` and `log.txt`. The Stage-1
checkpoint is cached in `stage1/` and reused when you run the script again.

### Results: ElephantAndWhale (seed 0)

Stage 1: merge objective, 1 epoch, lambda_m = 40. Zero-shot accuracy as a fraction; the paper's Table C2 values
are in parentheses.

| ElephantAndWhale | Pre-trained CLIP | Fine-tuned (Stage 1) | SUNO forget whale | SUNO forget elephant |
|---|---|---|---|---|
| Whale | 0.06 (0.19) | 0.49 (0.53) | **0.05** (0.00) | 0.48 (0.53) |
| Elephant | 0.65 (0.49) | 0.67 (0.71) | 0.69 (0.72) | **0.02** (0.00) |
| Acc (98 classes) | 0.57 (0.60) | 0.72 (0.76) | 0.71 (0.73) | 0.72 (0.74) |

Sense discovery found K = 3 clusters in both directions, and the discovered forget set was 100% pure:
312 whale images and 421 elephant images. Full output: `results/merge_ElephantAndWhale/`.

## Installation

```bash
pip install -r requirements.txt      # Python 3.10, PyTorch 2.7.1 + CUDA 11.8, OpenAI CLIP, peft
```

CIFAR-100 is downloaded by torchvision into `$SUNO_CIFAR_ROOT` (default `./cifar_data` in the Slurm scripts).

## Layout

| Path | Contents |
|---|---|
| `cifar_unlearn.py` | experiment 1: Stage 1, task queue, workers, status, table |
| `cifar_unlearn.sbatch` | Slurm launcher of experiment 1 (one worker per GPU on every node of the allocation) |
| `merge_unlearn.py` | experiment 2: merged-label data, Stage-1 merge objective, SUNO discovery + unlearning, table |
| `merge_unlearn.sbatch` | Slurm launcher of experiment 2 (1 GPU) |
| `cliperase_protocol.py` | GA / GradDiff / KL / EMMN / CLIPErase under the CLIPErase App. A.3 protocol |
| `suno/` | SUNO core: data, CLIP + LoRA model, Stage 1, SUNO unlearning, configuration |
| `baselines/` | baselines of the SUNO paper (Fisher is used here) |
| `evaluation/` | zero-shot accuracy (`accuracy.py`) |
| `data/cifar100/synthetic_homonym.py` | CIFAR-100 class list and predefined synthetic-homonym merges |
| `results/cifar100_all/` | results of experiment 1 (`summary.md`) and per-class A_f / A_r (`per_class.csv`) |
| `results/merge_ElephantAndWhale/` | results of experiment 2 for elephant + whale (`table.md`, `results.json`) |

## License

MIT (see `LICENSE`).

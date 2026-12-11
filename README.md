# SUNO: CIFAR-100 class-level unlearning over all 100 classes

Standard class-level unlearning on CIFAR-100 with CLIP ViT-B/32. In each run one class is the forget class and the
other 99 classes are the retain set. Every one of the 100 classes is the forget class once, and the results are
averaged over the 100 runs (mean, variance and standard deviation).

## Pipeline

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

## Results (seed 0, 100 forget classes)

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

## Installation

```bash
pip install -r requirements.txt      # Python 3.10, PyTorch 2.7.1 + CUDA 11.8, OpenAI CLIP, peft
```

CIFAR-100 is downloaded by torchvision into `$SUNO_CIFAR_ROOT` (default `./cifar_data` in the Slurm script).

## Running

The 701 tasks are 100 forget classes × 7 methods, plus one evaluation of the Stage-1 model. Every worker process
(one per GPU) takes tasks from a queue on the shared file system, so any number of GPUs, nodes and Slurm jobs can
work on one run.

- A task is claimed by creating `<out>/claims/<task>` atomically.
- Results are appended to `<out>/results/<worker>.jsonl`.
- Finished tasks are skipped, so a job can be resubmitted at any time and it resumes.
- A claim that is not refreshed for 15 minutes (its worker died) is taken over by another worker.
- A failed task is released and retried by another worker.

### With Slurm

Submit from the repository root:

```bash
mkdir -p logs
export PY=/path/to/env/bin/python SUNO_CIFAR_ROOT=/path/to/cifar
STAGE1=1 sbatch -p <partition> --gres=gpu:8 cifar_unlearn.sbatch          # builds Stage 1, then works on tasks
sbatch -p <other partition> --gres=gpu:4 cifar_unlearn.sbatch              # optional: more workers on the same queue
```

Before the full run, check the setup with a quick smoke test: `SMOKE=1 CLASSES="apple camel" STAGE1=1 sbatch ...`.

### Without Slurm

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

## Layout

| Path | Contents |
|---|---|
| `cifar_unlearn.py` | the experiment: Stage 1, task queue, workers, status, table |
| `cifar_unlearn.sbatch` | Slurm launcher (one worker per GPU on every node of the allocation) |
| `cliperase_protocol.py` | GA / GradDiff / KL / EMMN / CLIPErase under the CLIPErase App. A.3 protocol |
| `suno/` | SUNO core: data, CLIP + LoRA model, Stage 1, SUNO unlearning, configuration |
| `baselines/` | baselines of the SUNO paper (Fisher is used here) |
| `evaluation/` | zero-shot accuracy (`accuracy.py`) |
| `data/cifar100/synthetic_homonym.py` | CIFAR-100 class list and synthetic-homonym label merges |
| `results/cifar100_all/` | the table above (`summary.md`) and per-class A_f / A_r (`per_class.csv`) |

## License

MIT (see `LICENSE`).

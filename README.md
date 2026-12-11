# SUNO: Selective Unlearning for Homonyms in Vision-Language Models

**Ujjwal Kumar, Fathima Hanan Parakkot, P. K. Srijith**
Bayesian Reasoning and Inference Lab, Indian Institute of Technology Hyderabad

This is the official code for the paper. SUNO forgets one sense of a homonym (e.g. *apple* the fruit) in CLIP and
keeps its other senses (*apple* the company), without a sense-level partition of the data. **Sense discovery**
clusters the image embeddings of all images that share the homonym's text label (K-Means++, K by the elbow method)
and picks the cluster nearest to M exemplars of the forget sense. **Selective unlearning** trains LoRA adapters in
the image encoder: a forget loss makes the forget-sense images orthogonal to the shared prompt, and two retention
losses keep the other senses (target retain) and all other classes (global retain) close to the starting model.
The backbone is CLIP ViT-B/32. Every method starts from the same Stage-1 model, CLIP + LoRA fine-tuned on the target
dataset. That model is trained once per seed and cached.

```
suno/               method: config, data, CLIP + LoRA, Stage 1, sense discovery, losses, unlearning
baselines/          GA, GradDiff, KL Minimization, EMMN, Fisher (App. B.2)
cliperase/          CLIPErase reimplementation (App. B.1), see cliperase/README.md
evaluation/         accuracy (A_f / A_t / A_g), paraphrase retrieval, LiRA membership inference
scripts/            one driver per table, the shared engine run_unlearning.py, smoke_test.sh
configs/            main/: one YAML per table; ablations/: one YAML per ablation run (configs/ablations/README.md)
slurm/              Slurm launchers for the CIFAR-100 runs
data/               Homonym18K tools (data/homonym18k/README.md), CIFAR-100 notes (data/cifar100/README.md)
results/            saved CIFAR-100 results (Table 2, Table C2)
```

## Installation

Python 3.10, CUDA 11.8, PyTorch 2.7.1. All versions are pinned in `requirements.txt`. The CLIP weights are downloaded
the first time they are used.

```bash
conda create -n suno python=3.10 -y && conda activate suno
pip install -r requirements.txt
```

Each experiment runs on one GPU.

## Data and paths

* **Homonym18K** (15 homonyms, 30 senses, 500 train / 100 test images per sense). The images are not redistributed.
  To build them, follow [data/homonym18k/README.md](data/homonym18k/README.md). That gives `$SUNO_DATA_ROOT` and the
  apple exemplar folders in `$SUNO_EXEMPLAR_ROOT`, which runs that forget an apple sense need.
* **CIFAR-100** is downloaded by torchvision. Its synthetic homonyms are described in
  [data/cifar100/README.md](data/cifar100/README.md).

| variable | meaning | default |
|---|---|---|
| `SUNO_DATA_ROOT` | Homonym18K root with `train/<homonym>_<sense>/` and `test/<homonym>_<sense>/` | `data/homonym18k/images` |
| `SUNO_EXEMPLAR_ROOT` | forget exemplars, `<root>/<sense>/*.jpg` | `data/forget_exemplars` |
| `SUNO_CIFAR_ROOT` | torchvision CIFAR-100 root | `data/cifar100` |
| `SUNO_OUTPUT_ROOT` | results and the Stage-1 cache | `outputs` |

## Reproducing the paper

Run all commands from the repository root. A config path in the table means
`python scripts/run_unlearning.py --config configs/ablations/<path>`, with one run per file for a `{...}` pattern.

| Paper result | Command / config |
|---|---|
| Table 1: Homonym18K, 15 homonyms x 2 directions | `python scripts/table1_homonym18k.py` |
| Table 2: CIFAR-100, all 100 classes | `scripts/cifar_unlearn.py`, see [below](#cifar-100-table-2) |
| Table 3: synthetic homonym *reptile* | `python scripts/table3_reptile.py` |
| Table 4: bidirectional *bat* | `python scripts/table4_bat_bidirectional.py` |
| Tables 5-6 (Sec. 6.5): word vs. concept retrieval | `python scripts/table5_6_retrieval.py` |
| Fig. 3 (Sec. 7.1): number of exemplars | `exemplars/m{1,2,3,5,7,10}.yaml` |
| Table 7 (Sec. 7.2): loss components | `loss_components/{lf_only,lf_lt,lf_lg,full}.yaml` |
| Table 8 (Sec. 7.3): loss weights | `loss_weights/*.yaml` |
| Table 9 (Sec. 7.4): LoRA rank | `lora_rank/r{4,8,16,32}.yaml` |
| Fig. 4 (Sec. 7.5): elbow | `elbow/apple.yaml` (plot in `<output>/elbow/apple_fruit/seed0/`) |
| Table 10 (Sec. 7.6): clustering strategy | `clustering/*.yaml` |
| Table 11 (Sec. 7.7): gap-based selection | `gap_selection/k{2,3,4,5}_{single,gap}.yaml` |
| Table 12 (Sec. 7.8): membership inference (LiRA) | `python scripts/table12_mia_lira.py` |
| Table 13 (Sec. 7.9): sense imbalance | `imbalance/apple_s1once.yaml` |
| Table C2 (App. C.1): *ElephantAndWhale* | `python scripts/merge_unlearn.py --classes elephant whale`, see [below](#synthetic-homonym-on-cifar-100-table-c2) |
| Table D3 (App. D): ResNet-50 | `python scripts/table4_bat_bidirectional.py --config configs/ablations/backbone/rn50_bat.yaml` |
| Table E4 (App. E): LoRA placement | `lora_placement/*.yaml` |

The baselines of App. B are in `baselines/` (B.2) and `cliperase/` (B.1). Their hyper-parameters are under
`baselines.*` in `suno/config.py`. The LiRA driver trains Stage 1 for 10 epochs by default; add
`--set stage1.epochs=1` for one epoch. Its docstring describes staged and multi-GPU runs.

### Configs

`scripts/run_unlearning.py` and the `scripts/table*.py` drivers each load one YAML file from `configs/`. The config
is merged in this order: `suno.config.DEFAULTS`, then the YAML (which can extend another file with `base:`), then
the `SUNO_*` variables, then the command line. These scripts accept `--config`, `--seeds`, `--methods`,
`--homonyms`, `--directions`, `--output_dir`, `--set key.sub=value ...`, `--num_workers`, `--smoke` (tiny data,
2 steps per loop, numbers meaningless) and `--print_config` (prints the resolved config without starting a run).
All keys and their defaults are in `suno/config.py` and `scripts/experiment_config.py`. Example:

```bash
python scripts/table1_homonym18k.py --homonyms bank --directions bank_river --methods original suno \
    --seeds 0 1 2 --set discovery.num_exemplars=3
```

### CIFAR-100 (Table 2)

Each of the 100 classes is forgotten once; the other 99 classes form the retain set. A_f and A_r are averaged over
the 100 runs. Stage 1 runs for 4 epochs. GA, GradDiff, KL Minimization, EMMN and CLIPErase follow the CLIPErase
CIFAR-100 protocol (`scripts/cliperase_protocol.py`). Fisher and SUNO-P are the same as in the other tables. With a
single sense, SUNO is the same as SUNO-P. The 701 tasks are shared through a task queue in the output folder, so any
number of GPUs, nodes and Slurm jobs can work on one run, and resubmitting a job resumes it.

```bash
# Slurm (submit from the repository root)
export PY=/path/to/env/bin/python SUNO_CIFAR_ROOT=/path/to/cifar
STAGE1=1 sbatch -p <partition> --gres=gpu:8 slurm/cifar_unlearn.sbatch   # Stage 1, then tasks
sbatch -p <partition> --gres=gpu:4 slurm/cifar_unlearn.sbatch            # optional extra workers

# without Slurm
python scripts/cifar_unlearn.py stage1
CUDA_VISIBLE_DEVICES=0 python scripts/cifar_unlearn.py work --worker gpu0 &   # one worker per GPU
python scripts/cifar_unlearn.py status
python scripts/cifar_unlearn.py table                                        # summary.md, per_class.csv, results.json
```

Options: `--classes`, `--methods`, `--out` (default `outputs/cifar100_all`) and `--smoke`. With Slurm, use `CLASSES="..."`
and `SMOKE=1`. The saved results are in `results/cifar100_all/`.

### Synthetic homonym on CIFAR-100 (Table C2)

Several classes are merged under one text label, e.g. "a photo of ElephantAndWhale". Stage 1 uses the merge
objective of App. C.1. SUNO then forgets each merged class in turn.

```bash
python scripts/merge_unlearn.py --classes elephant whale                          # Table C2
python scripts/merge_unlearn.py --classes apple pear --label fruit --forget pear  # any classes / label / direction
MERGE="elephant whale" sbatch -p <partition> slurm/merge_unlearn.sbatch          # Slurm, 1 GPU
```

Options: `--seeds`, `--s1_epochs`, `--lambda_m`, `--out` (default `outputs/merge/<label>`) and `--smoke`. The saved
results are in `results/merge_ElephantAndWhale/`.

## Outputs

The shared engine writes to `$SUNO_OUTPUT_ROOT/<output_dir>` (`--output_dir` replaces this folder). It writes
`log.txt`, `config_resolved.yaml`, `runs.jsonl` (finished runs are skipped when a command is repeated),
`results.json` (mean / std over seeds) and LaTeX tables. For Tables 1, 3, 4, 6 and D3, `results.json` also holds the
paper's numbers under `comparison_with_paper`, for reference only. Stage-1 models are cached in
`$SUNO_OUTPUT_ROOT/stage1_ckpt/`; to retrain, delete that folder.

## Smoke test

```bash
export SUNO_DATA_ROOT=/path/to/homonym18k
bash scripts/smoke_test.sh               # Stage 1, discovery, SUNO, GA and evaluation on 'bat', tiny data
SMOKE_ALL=1 bash scripts/smoke_test.sh   # also the other drivers
```

## License

MIT, see `LICENSE`. The license covers the code only, not the Homonym18K images, which are third-party web content.

## Citation

```bibtex
@article{kumar2026suno,
  title   = {SUNO: Selective Unlearning for Homonyms in Vision-Language Models},
  author  = {Kumar, Ujjwal and Parakkot, Fathima Hanan and Srijith, P. K.},
  year    = {2026}
}
```

# CIFAR-100

The CIFAR-100 experiments use the official torchvision dataset. Nothing has to be prepared by hand:
`suno.data.Cifar100` and `suno.data.MergedCifar100` call `torchvision.datasets.CIFAR100(root, download=True)`.

```bash
export SUNO_CIFAR_ROOT=/path/to/cifar100     # default: data/cifar100 (relative to the working directory)
```

The archive downloaded by torchvision is `cifar-100-python.tar.gz` with md5 `eb9058c3a382ffc7106e4002c42a8d85`,
which is the copy used for the paper. torchvision checks this md5 itself.

Images are 32 x 32. They go through the same transform as Homonym18K: `Resize((224, 224))`, `ToTensor`, and
`Normalize` with the rounded CLIP mean/std (0.481, 0.457, 0.408) / (0.268, 0.261, 0.275).

## Settings

| experiment | dataset class | text labels | forget | retain |
|---|---|---|---|---|
| Table 2, class-level unlearning | `Cifar100` | 100 (`"a photo of <class>"`, underscores replaced by spaces) | the class `apple` | the other 99 classes (global retain; no target-retain set) |
| Table 3, synthetic multi-sense homonym `reptile` | `MergedCifar100` | 96 | `snake` | target retain: crocodile, dinosaur, lizard, turtle; global retain: the other 95 classes |
| App. C.1 / Table C2, `ElephantAndWhale` | `MergedCifar100` | 99 | `whale`, then `elephant` (two directions) | target retain: the other sense; global retain: the other 98 classes |

Table 2 has no homonym, so SUNO and SUNO-P coincide: discovery has nothing to separate. The SUNO row is
reported as the SUNO-P result and is not run separately (config `single_sense: true`).

## Synthetic homonyms

`synthetic_homonym.py` defines the merges as label remappings:

```python
from data.cifar100.synthetic_homonym import get_merge, get_directions, make_datasets
get_merge("elephant_and_whale")   # {"ElephantAndWhale": ["elephant", "whale"]}
get_merge("reptile")              # {"reptile": ["crocodile", "dinosaur", "lizard", "snake", "turtle"]}
train_ds, test_ds = make_datasets("reptile", transform)   # suno.data.MergedCifar100 train/test
```

Images of the merged classes are paired with `"a photo of <label>"` (e.g. `"a photo of reptile"`). The
zero-shot gallery has each merged label once. A prediction is correct iff it equals the image's coarse label.
The fine CIFAR labels stay available (`ds.targets`, `ds.idx_of("snake")`) for building the ground-truth
SUNO-P sets and for measuring the purity of sense discovery.

Stage 1 for the synthetic homonyms follows App. C.1. CLIP is fine-tuned for one epoch on the merged labels
with `L_merge = L_CLIP + lambda_m * ||z_ft - z_orig||^2`, i.e. `suno.stage1.train_stage1_merge`. The paper does
not state `lambda_m`. We use 40, the value in the original reptile code (config `stage1_merge.lambda_m`).

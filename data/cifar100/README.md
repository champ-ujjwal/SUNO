# CIFAR-100

CIFAR-100 needs no preparation. `torchvision.datasets.CIFAR100(root=$SUNO_CIFAR_ROOT, download=True)` downloads
the official archive; the default root is `data/cifar100`. The 32 x 32 images get the same transform as
Homonym18K: `Resize((224, 224))` and normalisation with the rounded CLIP mean/std.

| experiment | text labels | forget | retain | script |
|---|---|---|---|---|
| Table 2: class-level unlearning | 100 (`"a photo of <class>"`) | each class once | the other 99 classes | `scripts/cifar_unlearn.py` |
| Table 3: synthetic homonym `reptile` | 96 | snake | target: crocodile, dinosaur, lizard, turtle; global: the other 95 classes | `scripts/table3_reptile.py` |
| Table C2: synthetic homonym `ElephantAndWhale` | 99 | whale and elephant, one at a time | target: the other sense; global: the other 98 classes | `scripts/merge_unlearn.py --classes elephant whale` |

Table 2 has no homonym, so SUNO reduces to SUNO-P.

## Synthetic homonyms

A synthetic homonym merges several CIFAR-100 classes under one text label. Their images are all paired with
`"a photo of <label>"` (e.g. `"a photo of reptile"`), and the zero-shot gallery has the merged label once. A
prediction is correct if it equals the image's merged label. The original class labels are used only to pick
SUNO's forget exemplars, to build the SUNO-P sets, and to report per-class accuracy and the purity of sense
discovery.

`synthetic_homonym.py` defines the merges as `{label: [classes]}` dicts for `suno.data.MergedCifar100`
(`python data/cifar100/synthetic_homonym.py` prints them). `merge_unlearn.py` builds its merge from
`--classes` and `--label`.

Stage 1 follows App. C.1: one epoch of `L_merge = L_CLIP + λ_m ||z_ft − z_orig||²` with λ_m = 40
(`suno.stage1.train_stage1_merge`; config key `stage1_merge.lambda_m`, or `--lambda_m` in `merge_unlearn.py`).

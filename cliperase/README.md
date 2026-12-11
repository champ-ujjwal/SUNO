# CLIPErase baseline (reimplementation)

This folder holds the CLIPErase baseline used in the SUNO paper (Table 1 and the other comparison
tables). It is our own **reimplementation** that follows the method described in the CLIPErase paper.
It is **not** the official CLIPErase code, and it is not a patch of that code.

> T. Yang, L. Dai, X. Wang, M. Cheng, Y. Tian, X. Zhang. *CLIPErase: Efficient Unlearning of
> Visual-Textual Associations in CLIP.* Proceedings of the 63rd Annual Meeting of the Association for
> Computational Linguistics (Volume 1: Long Papers), pp. 30438-30452, 2025.

Please cite the CLIPErase paper if you use this baseline. If you want results that are comparable with
the CLIPErase paper itself, use the official implementation.

## Usage

```python
from suno import config, utils
from suno.model import model_from_state
from cliperase import run_cliperase

cfg = config.load_config("configs/<experiment>.yaml")
utils.setup(cfg)
utils.set_seed(seed)                        # the caller seeds, as for every method
model = model_from_state(stage1_state)      # copy of the shared Stage-1 ("Original") model
run_cliperase(model, train_ds, forget_idx, retain_idx, cfg, seed)   # trains in place, returns model
```

`retain_idx` holds every training image that is not in the forget set D_f, i.e. D_t ∪ D_g.
`cfg` can be a full config from `suno.config.load_config`, in which case `cfg["baselines"]["cliperase"]`
is used. It can also be that section on its own, or `None` to use the defaults below.

## Objective

Each step draws one forget batch from D_f and one retain batch from D_t ∪ D_g. The retain loader is
cycled, so an epoch is one pass over D_f.

```
L = λ_RM · L_RM + λ_FM · L_FM + λ_CM · L_CM

L_FM  forget module      mean_i cos(z_img(x_f,i), z_txt(p_f,i))        minimised, which pushes the forget
                                                                         images away from their prompt
L_RM  retention module   symmetric CLIP InfoNCE on the retain batch, temperature T
L_CM  consistency module KL(teacher ‖ student) of the image→text and text→image softmax distributions
                         on the retain batch (summed), teacher = frozen copy of the starting model
```

The code (`run.py`) is the `run_cliperase`, `_clip_contrastive` and `_kl_consistency` functions of our
consolidated research script, copied unchanged. The only differences are the number of epochs and the
optimiser, which are config values and now default to the paper's Appendix B.1 settings.

## Settings (defaults = SUNO paper, Appendix B.1)

| setting | value |
|---|---|
| starting model | shared Stage-1 model (CLIP ViT-B/32 + LoRA, 1 epoch of InfoNCE on the target dataset), the same start as every other method |
| trainable parameters | LoRA adapters of **both** the image and the text encoder (r = 8, α = 16, dropout 0.1, on `c_fc`/`c_proj`, the same LoRA configuration as all methods) |
| optimiser | AdamW (torch defaults apart from the learning rate), lr 5e-5 |
| epochs | 15 (passes over D_f) |
| batch size | 16 forget + 16 retain images per step |
| temperature T | 0.07 |
| λ_RM / λ_FM / λ_CM | 1.0 / 1.0 / 0.1 |
| prompts | the shared coarse prompt `"a photo of <homonym>"` for both senses (homonym setting). On CIFAR-100 it is `"a photo of <class>"` |
| gradient clipping | none |
| image preprocessing | Resize((224, 224)) + rounded CLIP mean/std, as for all methods |

Config keys (`baselines.cliperase`): `epochs`, `lr`, `batch`, `temp`, `l_rm`, `l_fm`, `l_cm`, plus the
optional keys `optimizer` (`adamw` by default, or `adam`) and `weight_decay` (`null` means the torch
default).

## How this differs from the official CLIPErase setup

We did not run or compare against the official code, so the list below only states what we changed on
purpose to fit the homonym setting. It does not claim to describe the official defaults.

* **Starting point.** Every method, CLIPErase included, starts from the same Stage-1 model, which is
  CLIP fine-tuned for one epoch on the target dataset (SUNO paper, Sec. 5.2). CLIPErase does not start
  from pre-trained CLIP.
* **Parameterisation.** Only the LoRA adapters (the same configuration as for the other methods) are
  updated, inserted into both encoders. CLIP's own weights stay frozen.
* **Text prompts.** Forget and retain pairs use the coarse homonym prompt. In the homonym setting, both
  senses share the same text, so the forget module lowers the similarity between the forget-sense
  images and the shared homonym prompt. The retention and consistency modules have to keep that same
  prompt aligned with the retained sense.
* **Retain data.** The retain set is the whole remaining training set (D_t ∪ D_g). One retain batch is
  drawn per forget batch.
* **Hyper-parameters.** We use the values of the SUNO paper's Appendix B.1 (15 epochs, AdamW, lr 5e-5,
  batch 16, T = 0.07, λ_RM = λ_FM = 1, λ_CM = 0.1). The SUNO authors chose them by tuning over a fixed
  search space for the best forget/retain trade-off.
* **Differences from our earlier internal runs.** The earlier internal version of this function used
  5 epochs and Adam. To reproduce those runs, set `baselines.cliperase.epochs=5` and
  `baselines.cliperase.optimizer=adam`.

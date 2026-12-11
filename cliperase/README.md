# CLIPErase baseline

Our reimplementation of CLIPErase (Yang et al., ACL 2025). It is not the official code. It is the CLIPErase
baseline of Tables 1, 3, 4, 5-6, 12 and D3, with the settings of Appendix B.1. For CIFAR-100 class-level
unlearning (Table 2), CLIPErase follows the CIFAR-100 protocol of the CLIPErase paper instead
(`scripts/cliperase_protocol.py`).

> T. Yang, L. Dai, X. Wang, M. Cheng, Y. Tian, X. Zhang. *CLIPErase: Efficient Unlearning of
> Visual-Textual Associations in CLIP.* Proceedings of the 63rd Annual Meeting of the Association for
> Computational Linguistics (Volume 1: Long Papers), pp. 30438-30452, 2025.

Please cite the CLIPErase paper if you use this baseline.

## Objective

Each step uses one forget batch from D_f and one retain batch from D_t ∪ D_g. The retain loader is cycled,
so one epoch is one pass over D_f.

```
L = λ_RM · L_RM + λ_FM · L_FM + λ_CM · L_CM

L_FM  forget module      mean cosine similarity of the forget images and their prompt (minimised)
L_RM  retention module   symmetric CLIP InfoNCE on the retain batch, temperature T
L_CM  consistency module KL(teacher ‖ student) of the image→text and text→image softmaxes on the retain
                         batch (summed); teacher = frozen copy of the starting model
```

## Settings (Appendix B.1)

| setting | value |
|---|---|
| starting model | the shared Stage-1 model, as for every method |
| trainable parameters | LoRA adapters of both the image and the text encoder (same LoRA configuration as the other methods) |
| text prompts | the coarse prompt `"a photo of <homonym>"`, shared by all senses of a homonym |
| optimiser | AdamW, lr 5e-5, no gradient clipping |
| epochs | 15 (passes over D_f) |
| batch size | 16 forget + 16 retain images per step |
| temperature T | 0.07 |
| λ_RM / λ_FM / λ_CM | 1.0 / 1.0 / 0.1 |

The values are in `suno/config.py` under `baselines.cliperase` (`epochs`, `lr`, `batch`, `temp`, `l_rm`,
`l_fm`, `l_cm`). Change them with `--set`, e.g. `--set baselines.cliperase.epochs=10`.

## Usage

`cliperase` is one of the `methods` of `scripts/run_unlearning.py` and of the table scripts built on it, e.g.

```bash
python scripts/table4_bat_bidirectional.py --methods original cliperase
```

In Python, `cliperase.run_cliperase(model, train_ds, forget_idx, retain_idx, cfg, seed)` trains `model`, a copy
of the Stage-1 model, in place and returns it. `retain_idx` holds every training image that is not in D_f.
`cfg` is a full config, its `baselines.cliperase` section, or `None` for the defaults. Call
`suno.utils.set_seed(seed)` before building the model.

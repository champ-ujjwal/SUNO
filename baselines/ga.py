"""
GA (Gradient Ascent), App. B.2: maximise the CLIP loss of the forget images (vision LoRA only).

    L = L_forget = -CE(100 * z_img @ T_gallery^T, y)        AdamW lr 1e-4, 2 epochs, batch 16

No retain data and no regulariser.
"""

from .common import resolve_hparams, unlearn_loop


# new: App. B.2 GA (author decision: forgetting objective only)
def run_ga(model, ds, forget_idx, retain_idx=None, cfg=None, seed=0):
    hp = resolve_hparams("ga", cfg)
    return unlearn_loop(model, ds, forget_idx, retain_idx if retain_idx is not None else [], seed, hp)

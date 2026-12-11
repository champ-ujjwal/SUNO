"""
GradDiff (Gradient Difference), App. B.2: forgetting objective + L2 feature preservation on retain data.

    L = L_forget(D_f) + coeff * 1/B sum_i ||z(x_r_i) - z_orig(x_r_i)||_2^2      x_r from D_t U D_g

z_orig = frozen Stage-1 (starting) model; squared L2 norm summed over the embedding dimensions and
averaged over the batch (suno.losses.representation_preservation_loss, the form of the SUNO retention
term). coeff = 0.5 (value of the existing code). AdamW lr 5e-4, 5 epochs, batch 16.
"""

import torch

from suno.losses import representation_preservation_loss
from suno.model import encode_no_grad
from suno.utils import DEVICE

from .common import encode_images, resolve_hparams, unlearn_loop


# new: App. B.2 GradDiff regulariser (author decision: L2 feature preservation to the Stage-1 model)
def graddiff_regularizer(ctx, retain_batch):
    imgs, prompts, _ = retain_batch
    z = encode_images(ctx.model, imgs, prompts)
    with torch.no_grad():
        z_orig, _ = encode_no_grad(ctx.teacher, imgs, list(prompts), DEVICE)
    return ctx.hp["coeff"] * representation_preservation_loss(z, z_orig.float())


# new: App. B.2 GradDiff
def run_graddiff(model, ds, forget_idx, retain_idx, cfg=None, seed=0):
    hp = resolve_hparams("graddiff", cfg)
    return unlearn_loop(model, ds, forget_idx, retain_idx, seed, hp, regularizer=graddiff_regularizer,
                        use_retain=True, needs_teacher=True)

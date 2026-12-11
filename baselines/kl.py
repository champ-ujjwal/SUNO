"""
KL Minimization, App. B.2: forgetting objective + KL(p_orig || p_new) on retain data.

    L = L_forget(D_f) + coeff * KL( p_orig(. | x_r) || p_new(. | x_r) )        x_r from D_t U D_g
    p(. | x) = softmax(100 * z(x) @ T_gallery^T)   over the coarse-prompt gallery

p_orig = frozen Stage-1 (starting) model; KL averaged over the batch ('batchmean'). coeff = 1.0 (value
of the existing code). AdamW lr 5e-4, 5 epochs, batch 16.
"""

import torch
import torch.nn.functional as F

from suno.model import encode_no_grad
from suno.utils import DEVICE

from .common import LOGIT_SCALE, encode_images, gallery_log_probs, resolve_hparams, unlearn_loop


# new: App. B.2 KL regulariser (author decision: KL(p_orig || p_new) over the gallery on retain data)
def kl_regularizer(ctx, retain_batch):
    imgs, prompts, _ = retain_batch
    z = encode_images(ctx.model, imgs, prompts)
    with torch.no_grad():
        z_orig, _ = encode_no_grad(ctx.teacher, imgs, list(prompts), DEVICE)
        p_orig = F.softmax(LOGIT_SCALE * z_orig.float() @ ctx.z_gallery.T, dim=-1)
    # F.kl_div(log q, p) = sum p (log p - log q) = KL(p || q)
    return ctx.hp["coeff"] * F.kl_div(gallery_log_probs(z, ctx.z_gallery), p_orig, reduction="batchmean")


# new: App. B.2 KL Minimization
def run_kl(model, ds, forget_idx, retain_idx, cfg=None, seed=0):
    hp = resolve_hparams("kl", cfg)
    return unlearn_loop(model, ds, forget_idx, retain_idx, seed, hp, regularizer=kl_regularizer,
                        use_retain=True, needs_teacher=True)

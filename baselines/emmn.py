"""
EMMN, App. B.2: forgetting objective + noise-consistency regulariser on retain data.

    L = L_forget(D_f) + coeff * 1/B sum_i ||z(x_r_i + s * eps_i) - z(x_r_i)||_2^2,   eps ~ N(0, I)

x_r from D_t U D_g; the noise is added to the normalised input tensor (s = noise_std = 0.05, value of the
existing code); both embeddings come from the model being trained (gradients through both). coeff = 1.0.
AdamW lr 5e-4, 5 epochs, batch 16.
"""

import torch

from .common import encode_images, resolve_hparams, unlearn_loop


# new: App. B.2 EMMN regulariser (author decision: noise consistency on retain data)
def emmn_regularizer(ctx, retain_batch):
    imgs, prompts, _ = retain_batch
    z = encode_images(ctx.model, imgs, prompts)
    noisy = imgs + ctx.hp["noise_std"] * torch.randn_like(imgs)
    z_n = encode_images(ctx.model, noisy, prompts)
    return ctx.hp["coeff"] * ((z_n - z) ** 2).sum(-1).mean()


# new: App. B.2 EMMN
def run_emmn(model, ds, forget_idx, retain_idx, cfg=None, seed=0):
    hp = resolve_hparams("emmn", cfg)
    return unlearn_loop(model, ds, forget_idx, retain_idx, seed, hp, regularizer=emmn_regularizer,
                        use_retain=True)

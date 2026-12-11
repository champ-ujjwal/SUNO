"""
SUNO selective unlearning (Eq. 9), the single implementation used for every table.

    L = lambda_f * (z^T t_h)^2  (D_f)  +  lambda_t * ||z - z_bar||^2  (D_t)  +  lambda_g * ||z - z_bar||^2  (D_g)

Vision LoRA only (text frozen), AdamW lr 5e-5, 17 epochs over D_f, batch 32 (forget, target-retain and
global-retain batches drawn in parallel; retain loaders are cycled), gradient-norm clipping at 1.0,
t_h = frozen text embedding of "a photo of <homonym>" from the starting model.
SUNO-P = the same function called with the ground-truth D_f / D_t.
"""

import torch

from . import config as _cfg
from . import utils as _u
from .losses import forget_loss
from .model import encode_no_grad, encode_with_grad, get_trainable_parameters, make_teacher, set_trainable_stage
from .utils import DEVICE, cycle, limited, loader


# from mia_evaluation.py:run_suno (HOMONYM / SUNO_* / LAMBDA_* constants -> parameters with the same defaults)
def run_suno(model, ds, forget_idx, target_idx, global_idx, seed, homonym,
             epochs=_cfg.SUNO_EPOCHS, lr=_cfg.SUNO_LR, batch=_cfg.SUNO_BATCH,
             lambda_f=_cfg.LAMBDA_F, lambda_t=_cfg.LAMBDA_T, lambda_g=_cfg.LAMBDA_G,
             grad_clip=_cfg.SUNO_GRAD_CLIP):
    """Eq. 9: l_f * (z^T t_h)^2 + l_t * ||z - z_bar||^2 (D_t) + l_g * ||z - z_bar||^2 (D_g).
    Trains ``model`` in place. target_idx may be empty (then the L_t term is 0)."""
    teacher = make_teacher(model)
    set_trainable_stage(model, train_vision_lora=True, train_text_lora=False)
    params = get_trainable_parameters(model)
    opt = torch.optim.AdamW(params, lr=lr)
    with torch.no_grad():
        _, t_h = encode_no_grad(teacher, torch.zeros(1, 3, 224, 224), [f"a photo of {homonym}"], DEVICE)
    t_iter = cycle(loader(ds, target_idx, batch, True, seed + 1000)) if len(target_idx) else None
    g_iter = cycle(loader(ds, global_idx, batch, True, seed + 2000))

    def retain(it):
        imgs, prompts, _ = next(it)
        z, _ = encode_with_grad(model, imgs, list(prompts), DEVICE, freeze_text=True)
        with torch.no_grad():
            z_bar, _ = encode_no_grad(teacher, imgs, list(prompts), DEVICE)
        return ((z.float() - z_bar.float()) ** 2).sum(-1).mean()

    for ep in range(epochs if not _u.SMOKE else 1):
        model.train()
        for imgs, prompts, _ in limited(loader(ds, forget_idx, batch, True, seed + ep), None):
            z, _ = encode_with_grad(model, imgs, list(prompts), DEVICE, freeze_text=True)
            l_f = forget_loss(z.float(), t_h.float().expand_as(z))
            l_t = retain(t_iter) if t_iter else torch.zeros((), device=DEVICE)
            l_g = retain(g_iter)
            loss = lambda_f * l_f + lambda_t * l_t + lambda_g * l_g
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
    del teacher
    return model

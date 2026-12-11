"""
Stage 1 (alignment): the 'Original' model every method starts from, and the 'Retrain' reference.

Recipe (mia_evaluation.py): CLIP InfoNCE on (image, coarse prompt) pairs, LoRA on both towers,
Adam lr 1e-5, batch 32, 1 epoch, seeded data order. ``train_stage1_merge`` adds the App. C.1
representation-preservation term for synthetic homonyms.
"""

import os

import torch
from tqdm import tqdm

from . import config as _cfg
from . import utils as _u
from .losses import contrastive_retain_loss, representation_preservation_loss
from .model import (encode_no_grad, encode_with_grad, fresh_model, get_trainable_parameters, make_teacher,
                    set_trainable_stage)
from .utils import DEVICE, limited, loader, set_seed


# from mia_evaluation.py:train_stage1 (lr / batch as parameters, same defaults)
def train_stage1(ds, idx, seed, epochs, log, lr=_cfg.STAGE1_LR, batch=_cfg.STAGE1_BATCH):
    set_seed(seed)
    model = fresh_model()
    set_trainable_stage(model, train_vision_lora=True, train_text_lora=True)
    opt = torch.optim.Adam(get_trainable_parameters(model), lr=lr)
    for ep in range(epochs):
        model.train()
        for imgs, prompts, _ in limited(tqdm(loader(ds, idx, batch, True, seed + ep),
                                             desc=f"Stage-1 ep{ep + 1}", leave=False), None):
            z_i, z_t = encode_with_grad(model, imgs, list(prompts), DEVICE)
            loss = contrastive_retain_loss(z_i, z_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
    log(f"  Stage-1 trained on {len(idx)} images ({epochs} epoch(s), seed {seed})")
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def train_stage1_merge(ds, idx, seed, epochs, log, lr=_cfg.STAGE1_LR, batch=_cfg.STAGE1_BATCH,
                       lambda_m=_cfg.STAGE1_LAMBDA_M):
    """Synthetic-homonym Stage 1 (App. C.1): L_merge = L_CLIP + lambda_m * L_ref,
    L_ref = 1/N sum_i ||z_ft_i - z_i||^2 between the normalised image embeddings of the model being
    fine-tuned and of the frozen model it starts from (pre-trained CLIP; fresh LoRA is the identity).
    Everything else is train_stage1 (same seeding, loader, optimiser, lr, batch). lambda_m = 40 is the
    value of the legacy reptile code (the paper does not state it); note that the legacy code used
    F.mse_loss (mean over the 512 dims) while this follows the paper's squared L2 norm."""
    set_seed(seed)
    model = fresh_model()
    ref = make_teacher(model)
    set_trainable_stage(model, train_vision_lora=True, train_text_lora=True)
    opt = torch.optim.Adam(get_trainable_parameters(model), lr=lr)
    for ep in range(epochs):
        model.train()
        for imgs, prompts, _ in limited(tqdm(loader(ds, idx, batch, True, seed + ep),
                                             desc=f"Stage-1 merge ep{ep + 1}", leave=False), None):
            z_i, z_t = encode_with_grad(model, imgs, list(prompts), DEVICE)
            with torch.no_grad():
                z_old, _ = encode_no_grad(ref, imgs, list(prompts), DEVICE)
            loss = contrastive_retain_loss(z_i, z_t) + lambda_m * representation_preservation_loss(z_i, z_old)
            opt.zero_grad()
            loss.backward()
            opt.step()
    del ref
    log(f"  Stage-1 (merge, lambda_m={lambda_m}) trained on {len(idx)} images ({epochs} epoch(s), seed {seed})")
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


# from mia_evaluation.py:get_stage1 (atomic save; optional merge objective)
def get_stage1(name, ds, idx, seed, epochs, ckpt_dir, log, lr=_cfg.STAGE1_LR, batch=_cfg.STAGE1_BATCH,
               lambda_m=None):
    """Load '<ckpt_dir>/<name>_e<epochs>_seed<seed>.pt' or train and cache it (never cached in smoke mode).
    lambda_m=None -> train_stage1; a number -> train_stage1_merge with that lambda_m.
    The cache key is the file name only: use a different name or ckpt_dir for different data / recipes."""
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"{name}_e{epochs}_seed{seed}.pt")
    if os.path.exists(path) and not _u.SMOKE:
        log(f"  [ckpt] loading {path}")
        return torch.load(path, map_location="cpu")
    if lambda_m is None:
        state = train_stage1(ds, idx, seed, epochs, log, lr=lr, batch=batch)
    else:
        state = train_stage1_merge(ds, idx, seed, epochs, log, lr=lr, batch=batch, lambda_m=lambda_m)
    if not _u.SMOKE:
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
    return state


def stage1_ckpt_dir(cfg, *parts):
    """Default Stage-1 checkpoint cache: <output_root>/stage1_ckpt[/<parts>]."""
    return _cfg.output_dir(cfg, "stage1_ckpt", *parts)

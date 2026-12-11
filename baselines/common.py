"""
Shared pieces of the standard unlearning baselines (paper Appendix B.2) and the run_baseline dispatcher.

These baselines are NEW implementations of Appendix B.2 as written in the paper (author decision); they
are not copies of the legacy research scripts. Common protocol (identical for every baseline):

  * start from a copy of the shared Stage-1 ('Original') model, built by the caller;
  * only the vision-tower LoRA is trained, the text tower is frozen (App. B.2);
  * AdamW (torch defaults apart from the learning rate), batch 16, no gradient clipping;
  * forgetting objective (used by every baseline; GA uses only this term) = NEGATIVE CLIP loss on the
    forget images over the coarse-prompt text gallery:

        L_forget = - CE( 100 * z_img @ T_gallery^T , y = true coarse class of the image )

    T_gallery = normalised text embeddings of "a photo of <coarse class>" of the starting model
    (constant during training because the text tower is frozen); 100 = the fixed CLIP logit scale used
    everywhere in the original code;
  * data-dependent regularisers (GradDiff, KL, EMMN) are computed on retain batches drawn from
    retain_idx (= D_t U D_g), cycled alongside the forget batches (one retain batch per forget batch);
    Fisher's regulariser is a parameter term and GA has none, so these two never load retain data;
  * an epoch is one pass over D_f (forget loader seeded seed + epoch, retain loader seed + 1000, as in
    the CLIPErase / SUNO loops of mia_evaluation.py).

Seeding follows mia_evaluation.py:main: the caller calls suno.utils.set_seed(seed) before building the
model; seed is used here only for the data order.
"""

import copy

import torch
import torch.nn.functional as F

from suno import config as _cfg
from suno.model import (encode_with_grad, get_trainable_parameters, make_teacher, set_trainable_stage,
                        text_gallery)
from suno.utils import DEVICE, cycle, limited, loader

METHODS = ["ga", "graddiff", "kl", "emmn", "fisher"]
DISPLAY = {"ga": "GA", "graddiff": "GradDiff", "kl": "KL Minimization", "emmn": "EMMN", "fisher": "Fisher"}

LOGIT_SCALE = 100.0            # fixed CLIP logit scale of the original code (100 * z_img @ z_txt^T)
DEFAULT_OPTIMIZER = "adamw"    # App. B.2: AdamW for every baseline


# ============================================================
# CONFIG
# ============================================================

def resolve_hparams(method, cfg=None):
    """Hyper-parameters of one baseline: suno.config.DEFAULTS['baselines'][method] overridden by ``cfg``.

    ``cfg`` may be None, a full config from suno.config.load_config (uses cfg['baselines'][method]),
    a dict of baseline sections ({method: {...}}), or the section of this method itself.
    Extra optional keys: 'optimizer' ('adamw' default | 'adam'), 'weight_decay' (None = torch default).
    """
    hp = copy.deepcopy(_cfg.DEFAULTS["baselines"][method])
    hp.setdefault("optimizer", DEFAULT_OPTIMIZER)
    hp.setdefault("weight_decay", None)
    if cfg is None:
        return hp
    if isinstance(cfg.get("baselines"), dict):
        section = cfg["baselines"].get(method, {}) or {}
    elif isinstance(cfg.get(method), dict):
        section = cfg[method]
    else:
        section = cfg
    return _cfg.deep_merge(hp, section)


def make_optimizer(params, hp):
    """AdamW (default) or Adam with lr = hp['lr']; weight decay = torch default unless hp['weight_decay']."""
    name = str(hp.get("optimizer", DEFAULT_OPTIMIZER)).lower()
    kw = {"lr": hp["lr"]}
    if hp.get("weight_decay") is not None:
        kw["weight_decay"] = hp["weight_decay"]
    if name == "adamw":
        return torch.optim.AdamW(params, **kw)
    if name == "adam":
        return torch.optim.Adam(params, **kw)
    raise ValueError(f"unknown optimizer '{name}' (use 'adamw' or 'adam')")


# ============================================================
# FORGETTING OBJECTIVE
# ============================================================

def coarse_labels(ds, labels):
    """Coarse (text-gallery) class of each fine label returned by the dataset.
    HomonymDataset / MergedCifar100 map senses to their coarse label; Cifar100 is the identity."""
    labels = torch.as_tensor(labels).long()
    coarse_of_class = getattr(ds, "coarse_of_class", None)
    if coarse_of_class is not None:
        labels = torch.as_tensor(coarse_of_class, dtype=torch.long)[labels]
    return labels.to(DEVICE)


def forget_objective(z_img, z_gallery, y):
    """L_forget = -CE(100 * z_img @ T_gallery^T, y): negative CLIP (zero-shot) loss on the forget images.
    Minimising it performs gradient ascent on the CLIP classification loss of the true coarse class."""
    return -F.cross_entropy(LOGIT_SCALE * z_img @ z_gallery.T, y)


def gallery_log_probs(z_img, z_gallery):
    """log-softmax over the coarse-prompt gallery (used by the KL baseline)."""
    return F.log_softmax(LOGIT_SCALE * z_img @ z_gallery.T, dim=-1)


# ============================================================
# SHARED TRAINING LOOP
# ============================================================

class Context:
    """What a regulariser may use: the model being unlearned, the frozen starting model (teacher, or None),
    the trainable parameters, the text gallery and the baseline hyper-parameters."""

    def __init__(self, model, teacher, params, z_gallery, hp):
        self.model = model
        self.teacher = teacher
        self.params = params
        self.z_gallery = z_gallery
        self.hp = hp


def encode_images(model, imgs, prompts):
    """Image embeddings (normalised, float32) with gradients through the vision LoRA; text tower frozen."""
    z, _ = encode_with_grad(model, imgs, list(prompts), DEVICE, freeze_text=True)
    return z.float()


def unlearn_loop(model, ds, forget_idx, retain_idx, seed, hp, regularizer=None, use_retain=False,
                 needs_teacher=False):
    """Generic App. B.2 loop: loss = L_forget(forget batch) [+ regularizer(ctx, retain batch)].

    regularizer(ctx, retain_batch) -> scalar tensor (already multiplied by its coefficient);
    retain_batch = (imgs, prompts, labels) from retain_idx if use_retain else None.
    Trains ``model`` in place and returns it.
    """
    teacher = make_teacher(model) if needs_teacher else None
    set_trainable_stage(model, train_vision_lora=True, train_text_lora=False)
    params = get_trainable_parameters(model)
    opt = make_optimizer(params, hp)
    z_gallery = text_gallery(model, ds).to(DEVICE)
    ctx = Context(model, teacher, params, z_gallery, hp)

    r_iter = None
    if use_retain:
        if len(retain_idx) == 0:
            raise ValueError("this baseline needs a non-empty retain set (D_t U D_g)")
        r_iter = cycle(loader(ds, retain_idx, hp["batch"], True, seed + 1000))

    for ep in range(hp["epochs"]):
        model.train()
        for imgs, prompts, labels in limited(loader(ds, forget_idx, hp["batch"], True, seed + ep), None):
            z = encode_images(model, imgs, prompts)
            loss = forget_objective(z, z_gallery, coarse_labels(ds, labels))
            if regularizer is not None:
                loss = loss + regularizer(ctx, next(r_iter) if r_iter is not None else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
    del teacher
    return model


# ============================================================
# DISPATCHER
# ============================================================

def _runners():
    from . import emmn, fisher, ga, graddiff, kl
    return {"ga": ga.run_ga, "graddiff": graddiff.run_graddiff, "kl": kl.run_kl,
            "emmn": emmn.run_emmn, "fisher": fisher.run_fisher}


def run_baseline(method, model, ds, forget_idx, retain_idx, cfg=None, seed=0):
    """Run one App. B.2 baseline in place on ``model`` (a copy of the Stage-1 model) and return it.

    method      'ga' | 'graddiff' | 'kl' | 'emmn' | 'fisher'
    forget_idx  indices of D_f in ``ds``; retain_idx = D_t U D_g (ignored by GA and Fisher)
    cfg         see resolve_hparams (full config, baseline sections, or this method's section)
    """
    method = method.lower()
    runners = _runners()
    if method not in runners:
        raise ValueError(f"unknown baseline '{method}'; choose from {METHODS} (CLIPErase: cliperase.run)")
    return runners[method](model, ds, forget_idx, retain_idx, cfg=cfg, seed=seed)

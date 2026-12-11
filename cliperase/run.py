"""
CLIPErase baseline (reimplementation; see cliperase/README.md).

Loss on every step (one forget batch from D_f, one retain batch from D_t U D_g, both batch 16):

    L = l_rm * L_RM + l_fm * L_FM + l_cm * L_CM
    L_FM = mean_i cos(z_img(x_f_i), z_txt(prompt_f_i))                         (forget module, minimised)
    L_RM = symmetric CLIP InfoNCE on the retain batch, temperature T            (retention module)
    L_CM = KL(teacher || student) of the image->text and text->image softmaxes  (consistency module)
           on the retain batch, teacher = frozen copy of the starting (Stage-1) model

LoRA on BOTH towers is trained (original CLIPErase design, paper Sec. 5.2 / App. B.1).
Defaults = App. B.1: 15 epochs, AdamW lr 5e-5, batch 16, T = 0.07, l_rm = 1, l_fm = 1, l_cm = 0.1
(cfg['baselines']['cliperase']). The loss code is mia_evaluation.py:run_cliperase unchanged; only the
number of epochs (5 -> 15) and the optimiser (Adam -> AdamW) differ from that function, and both are
config values ('epochs', 'optimizer': 'adamw' | 'adam').

Seeding follows mia_evaluation.py:main: the caller calls suno.utils.set_seed(seed) before building the
model; seed is used here only for the data order.
"""

import torch
import torch.nn.functional as F

from baselines.common import make_optimizer, resolve_hparams
from suno.model import encode_no_grad, encode_with_grad, get_trainable_parameters, make_teacher, set_trainable_stage
from suno.utils import DEVICE, cycle, limited, loader


# from mia_evaluation.py:_clip_contrastive
def _clip_contrastive(zi, zt, temp):
    logits = zi @ zt.T / temp
    lab = torch.arange(len(zi), device=logits.device)
    return (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2


# from mia_evaluation.py:_kl_consistency
def _kl_consistency(si, st, ti, tt, temp):
    kl_i = F.kl_div(F.log_softmax(si @ st.T / temp, -1), F.softmax(ti @ tt.T / temp, -1), reduction="batchmean")
    kl_t = F.kl_div(F.log_softmax(st @ si.T / temp, -1), F.softmax(tt @ ti.T / temp, -1), reduction="batchmean")
    return kl_i + kl_t


# from mia_evaluation.py:run_cliperase (BASELINE_CFG -> cfg; optimiser from cfg, default AdamW; returns model)
def run_cliperase(model, ds, forget_idx, retain_idx, cfg=None, seed=0):
    """CLIPErase reimplementation with the shared coarse homonym prompt (homonym setting).
    Trains ``model`` in place and returns it. retain_idx = D_t U D_g (all training images not in D_f)."""
    cfg = resolve_hparams("cliperase", cfg)
    teacher = make_teacher(model)
    set_trainable_stage(model, train_vision_lora=True, train_text_lora=True)
    opt = make_optimizer(get_trainable_parameters(model), cfg)
    r_iter = cycle(loader(ds, retain_idx, cfg["batch"], True, seed + 1000))
    for ep in range(cfg["epochs"]):
        model.train()
        for f_imgs, f_prompts, _ in limited(loader(ds, forget_idx, cfg["batch"], True, seed + ep), None):
            r_imgs, r_prompts, _ = next(r_iter)
            zf_i, zf_t = encode_with_grad(model, f_imgs, list(f_prompts), DEVICE, freeze_text=False)
            zr_i, zr_t = encode_with_grad(model, r_imgs, list(r_prompts), DEVICE, freeze_text=False)
            with torch.no_grad():
                zo_i, zo_t = encode_no_grad(teacher, r_imgs, list(r_prompts), DEVICE)
            l_fm = (zf_i.float() * zf_t.float()).sum(-1).mean()
            l_rm = _clip_contrastive(zr_i.float(), zr_t.float(), cfg["temp"])
            l_cm = _kl_consistency(zr_i.float(), zr_t.float(), zo_i.float(), zo_t.float(), cfg["temp"])
            loss = cfg["l_rm"] * l_rm + cfg["l_fm"] * l_fm + cfg["l_cm"] * l_cm
            opt.zero_grad()
            loss.backward()
            opt.step()
    del teacher
    return model

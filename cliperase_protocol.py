"""
Baselines under the CLIPErase protocol (Yang et al., "CLIPErase: Efficient Unlearning of Visual-Textual
Associations in CLIP", ACL 2025, arXiv:2410.23330), CIFAR-100 setting.

Protocol (CLIPErase Sec. 5.1 "Implementation Details" + App. A.3, CIFAR-100):
    20 epochs, batch size 16, Adam, initial lr 1e-6; CLIPErase loss weights lambda1 = 1 (L_RM),
    lambda2 = 3 (L_FM), lambda3 = 3 (L_CM). CLIPErase modifies BOTH encoders; lr 1e-6 is a full fine-tuning
    rate, so (author decision) the Stage-1 LoRA is merged into the CLIP weights, the model is cast to float32
    (an Adam step of 1e-6 would be rounded away on fp16 weights) and every weight of both encoders is trained
    (logit_scale frozen).
    One epoch = one pass over D_f (500 images, 32 steps of 16); methods that use retain data draw one retain
    batch of 16 from D_r = all other training images per step (cycled loader). [author decision]
    CLIPErase selects "the best checkpoint from the validation set"; its selection criterion is not given,
    so the final model is evaluated (no checkpoint selection).

CLIP loss used by GA / GradDiff / KL / EMMN ("prediction errors" in CLIPErase Sec. 5.1 / App. A.5):
    L_CLIP(x, y) = CE(100 * f_img(x) . T^T, y),  T = f_txt("a photo of <c>") for the 100 CIFAR classes,
    computed with gradients by the current text encoder at every step (both encoders are trained).
    This is CLIP's Eq. 1 with the class prompts as the text candidates (100 = 1/tau, CLIP's logit scale).
    The in-batch form of Eq. 1 cannot be used for the forget set: every forget image has the same prompt, so the
    in-batch softmax is uniform and its gradient is zero.

Baselines shared by CLIPErase and the SUNO paper (definitions of the works CLIPErase cites):
    GA        (Yao et al., 2023)    L = -L_CLIP(D_f)
    GradDiff  (Liu et al., 2022)    L = -L_CLIP(D_f) + L_CLIP(D_r)
    KL        (Maini et al., 2024)  L = -L_CLIP(D_f) + KL( p_orig(.|x_r) || p_u(.|x_r) ),  p = softmax over the
                                    100 class prompts, p_orig from the frozen starting (Stage-1) model
    EMMN      (Chundawat et al., 2023, UNSIR "error-maximising noise"):
                1. noise: N (n_noise images, input space) maximises the forget-class error of the frozen model,
                   min_N  -CE(f(N), y_f) + 0.1 * mean_i ||N_i||^2  (UNSIR: Adam lr 0.1, 5 x 8 steps, lambda 0.1)
                2. impair: 20 epochs x |D_f|/16 steps, each step CE(f(N_batch), y_f) + CE(f(x_r), y_r)
                3. repair: one pass over the retain subset, CE(f(x_r), y_r)
                retain subset = emmn.retain_per_class images of every retained class (UNSIR uses a subset of D_r)
    CLIPErase (Eq. 2-5)             L = 1 * L_RM + 3 * L_FM + 3 * L_CM
                L_FM = mean_n f_img(x_f) . f_txt(t_f)                     (Eq. 2, forget batch)
                L_RM = -mean_n log softmax_n(f_img(x_r) . f_txt(t_r) / tau)  (Eq. 3, in-batch, image->text)
                L_CM = KL(p_o^img || p_u^img) + KL(p_o^txt || p_u^txt)     (Eq. 4, retain batch, teacher = start)
                tau = 0.01 (CLIP's learned temperature; CLIPErase does not state a value)
"""

import time

import clip
import numpy as np
import torch
import torch.nn.functional as F

from suno import utils as U
from suno.model import make_teacher, model_from_state
from suno.utils import DEVICE, cycle, limited, loader

LOGIT_SCALE = 100.0

PROTOCOL = {
    "epochs": 20, "batch": 16, "lr": 1e-6,                       # CLIPErase App. A.3 (CIFAR-100)
    "cliperase": {"l_rm": 1.0, "l_fm": 3.0, "l_cm": 3.0},       # lambda1, lambda2, lambda3 (App. A.3)
    "emmn": {"n_noise": 32, "noise_lr": 0.1, "noise_steps": 40, "noise_l2": 0.1,   # UNSIR values
             "retain_per_class": 50, "repair_epochs": 1},
}

FULL_FT_METHODS = ("ga", "graddiff", "kl", "emmn", "cliperase")


# ============================================================
# MODEL: Stage-1 LoRA merged into float32 CLIP, every weight trainable
# ============================================================

def _merge(peft_module):
    return peft_module.merge_and_unload()


def full_ft_model(stage1_state, log=print):
    """Stage-1 model (CLIP + LoRA on both towers) -> plain float32 CLIP with the LoRA merged into the weights.
    Checks that merging does not change the embeddings, then makes every parameter except logit_scale trainable."""
    m = model_from_state(stage1_state).float().eval()
    x = torch.randn(4, 3, 224, 224, device=DEVICE)
    tok = clip.tokenize(["a photo of apple", "a photo of camel"]).to(DEVICE)
    with torch.no_grad():
        zi0, zt0 = m.encode_image(x).float(), m.encode_text(tok).float()
    m.visual = _merge(m.visual)
    m.transformer = _merge(m.transformer)
    m = m.float().to(DEVICE).eval()
    assert not any("lora_" in n for n, _ in m.named_parameters()), "LoRA layers left after merging"
    with torch.no_grad():
        di = (m.encode_image(x).float() - zi0).abs().max().item()
        dt = (m.encode_text(tok).float() - zt0).abs().max().item()
    assert di < 1e-3 and dt < 1e-3, f"merged model differs from the LoRA model (img {di:.2e}, txt {dt:.2e})"
    for n, p in m.named_parameters():
        p.requires_grad = n != "logit_scale"
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f"    full FT: LoRA merged (max |dz| img {di:.1e} txt {dt:.1e}), {n_tr / 1e6:.1f}M trainable float32 params")
    return m


# ============================================================
# CLIP HELPERS
# ============================================================

def class_tokens(ds):
    """Prompts of the zero-shot gallery: the 100 classes (Cifar100) or the merged labels (MergedCifar100, e.g. 96
    for the 'reptile' homonym). coarse_names == classes for Cifar100."""
    return clip.tokenize([f"a photo of {c}" for c in getattr(ds, "coarse_names", ds.classes)]).to(DEVICE)


def gallery_y(ds, y):
    """Fine class index (what the loaders return) -> index in the gallery of class_tokens (identity for Cifar100)."""
    if hasattr(ds, "coarse_of_class"):
        return torch.as_tensor(ds.coarse_of_class[np.asarray(y)], dtype=torch.long)
    return y


def img_emb(model, x):
    return F.normalize(model.encode_image(x.to(DEVICE)).float(), dim=-1)


def txt_emb(model, tokens):
    return F.normalize(model.encode_text(tokens).float(), dim=-1)


def clip_ce(model, x, y, T):
    """L_CLIP over the class-prompt gallery T (Eq. 1 with the class prompts as text candidates)."""
    return F.cross_entropy(LOGIT_SCALE * img_emb(model, x) @ T.T, y.to(DEVICE))


def _adam(model, lr):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def _epochs(hp):
    return 1 if U.SMOKE else hp["epochs"]


# ============================================================
# GA / GradDiff / KL
# ============================================================

def run_gradient_baseline(method, model, ds, f_idx, r_idx, seed, hp, log):
    """GA: -L_CLIP(D_f).  GradDiff: -L_CLIP(D_f) + L_CLIP(D_r).  KL: -L_CLIP(D_f) + KL(p_orig || p_u) on D_r."""
    tokens = class_tokens(ds)
    teacher, T_o = None, None
    if method == "kl":
        teacher = make_teacher(model)
        with torch.no_grad():
            T_o = txt_emb(teacher, tokens)
    opt = _adam(model, hp["lr"])
    r_iter = cycle(loader(ds, r_idx, hp["batch"], True, seed + 1000)) if method != "ga" else None
    for ep in range(_epochs(hp)):
        model.train()
        lf, lr_ = [], []
        for xf, _, yf in limited(loader(ds, f_idx, hp["batch"], True, seed + ep), None):
            T = txt_emb(model, tokens)
            l_f = clip_ce(model, xf, gallery_y(ds, yf), T)
            loss = -l_f
            if method == "graddiff":
                xr, _, yr = next(r_iter)
                l_r = clip_ce(model, xr, gallery_y(ds, yr), T)
                loss = loss + l_r
                lr_.append(l_r.item())
            elif method == "kl":
                xr, _, _ = next(r_iter)
                log_p_u = F.log_softmax(LOGIT_SCALE * img_emb(model, xr) @ T.T, dim=-1)
                with torch.no_grad():
                    p_o = F.softmax(LOGIT_SCALE * img_emb(teacher, xr) @ T_o.T, dim=-1)
                l_r = F.kl_div(log_p_u, p_o, reduction="batchmean")      # KL(p_orig || p_u)
                loss = loss + l_r
                lr_.append(l_r.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            lf.append(l_f.item())
        if ep % 5 == 4 or ep == _epochs(hp) - 1:
            log(f"    ep{ep + 1:>2} L_CLIP(D_f)={np.mean(lf):.3f} (ascended)"
                + (f"  retain term={np.mean(lr_):.4f}" if lr_ else ""))
    del teacher
    return model


# ============================================================
# EMMN (UNSIR error-maximising noise: noise -> impair -> repair)
# ============================================================

def retain_subset(ds, r_idx, per_class, seed):
    rng = np.random.RandomState(seed)
    y = ds.targets[r_idx]
    keep = [rng.permutation(r_idx[y == c])[:per_class] for c in np.unique(y)]
    return np.sort(np.concatenate(keep))


def run_emmn(model, ds, f_idx, r_idx, seed, hp, log):
    e = hp["emmn"]
    tokens = class_tokens(ds)
    fc = int(ds.coarse_targets[f_idx[0]])      # gallery index of the forget label
    sub = retain_subset(ds, r_idx, 2 if U.SMOKE else e["retain_per_class"], seed)

    # 1. error-maximising noise for the forget class (model frozen)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    with torch.no_grad():
        T0 = txt_emb(model, tokens)
    g = torch.Generator(device="cpu").manual_seed(seed + 4000)
    noise = torch.randn(e["n_noise"], 3, 224, 224, generator=g).to(DEVICE).requires_grad_(True)
    opt_n = torch.optim.Adam([noise], lr=e["noise_lr"])
    for step in range(2 if U.SMOKE else e["noise_steps"]):
        opt_n.zero_grad()
        tot = 0.0
        for chunk in noise.split(hp["batch"]):
            y = torch.full((len(chunk),), fc, device=DEVICE)
            l = (-F.cross_entropy(LOGIT_SCALE * img_emb(model, chunk) @ T0.T, y)
                 + e["noise_l2"] * chunk.pow(2).sum((1, 2, 3)).mean()) * len(chunk) / len(noise)
            l.backward()
            tot += l.item()
        opt_n.step()
    noise = noise.detach()
    with torch.no_grad():
        ce_noise = F.cross_entropy(LOGIT_SCALE * img_emb(model, noise[:hp["batch"]]) @ T0.T,
                                   torch.full((min(hp["batch"], len(noise)),), fc, device=DEVICE)).item()
    log(f"    noise: {len(noise)} images, final objective {tot:.3f}, CE(noise, forget class) = {ce_noise:.3f}")
    for n, p in model.named_parameters():
        p.requires_grad_(n != "logit_scale")

    # 2. impair: noise labelled with the forget class + retain images, 20 epochs of |D_f|/batch steps
    opt = _adam(model, hp["lr"])
    r_iter = cycle(loader(ds, sub, hp["batch"], True, seed + 1000))
    steps = int(np.ceil(len(f_idx) / hp["batch"]))
    gi = torch.Generator(device="cpu").manual_seed(seed + 5000)
    for ep in range(_epochs(hp)):
        model.train()
        li = []
        for _ in limited(range(steps), None):
            T = txt_emb(model, tokens)
            nb = noise[torch.randint(len(noise), (hp["batch"],), generator=gi)]
            xr, _, yr = next(r_iter)
            loss = (F.cross_entropy(LOGIT_SCALE * img_emb(model, nb) @ T.T,
                                    torch.full((len(nb),), fc, device=DEVICE))
                    + clip_ce(model, xr, gallery_y(ds, yr), T))
            opt.zero_grad()
            loss.backward()
            opt.step()
            li.append(loss.item())
        if ep % 5 == 4 or ep == _epochs(hp) - 1:
            log(f"    impair ep{ep + 1:>2} loss={np.mean(li):.3f}")

    # 3. repair: retain subset only
    for ep in range(e["repair_epochs"]):
        model.train()
        lr_ = []
        for xr, _, yr in limited(loader(ds, sub, hp["batch"], True, seed + 3000 + ep), None):
            T = txt_emb(model, tokens)
            loss = clip_ce(model, xr, gallery_y(ds, yr), T)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lr_.append(loss.item())
        log(f"    repair ep{ep + 1} on {len(sub)} retain images: L_CLIP={np.mean(lr_):.3f}")
    return model


# ============================================================
# CLIPErase (Eq. 2-5, App. A.3 weights)
# ============================================================

def run_cliperase(model, ds, f_idx, r_idx, seed, hp, log):
    c = hp["cliperase"]
    teacher = make_teacher(model)
    opt = _adam(model, hp["lr"])
    r_iter = cycle(loader(ds, r_idx, hp["batch"], True, seed + 1000))
    tok = lambda prompts: clip.tokenize(list(prompts)).to(DEVICE)   # noqa: E731
    for ep in range(_epochs(hp)):
        model.train()
        acc = {"fm": [], "rm": [], "cm": []}
        for xf, pf, _ in limited(loader(ds, f_idx, hp["batch"], True, seed + ep), None):
            xr, pr, _ = next(r_iter)
            zf_i, zf_t = img_emb(model, xf), txt_emb(model, tok(pf))
            zr_i, zr_t = img_emb(model, xr), txt_emb(model, tok(pr))
            with torch.no_grad():
                zo_i, zo_t = img_emb(teacher, xr), txt_emb(teacher, tok(pr))
            l_fm = (zf_i * zf_t).sum(-1).mean()                                          # Eq. 2
            s_u, s_o = LOGIT_SCALE * zr_i @ zr_t.T, LOGIT_SCALE * zo_i @ zo_t.T
            l_rm = F.cross_entropy(s_u, torch.arange(len(s_u), device=DEVICE))           # Eq. 3
            l_cm = (F.kl_div(F.log_softmax(s_u, -1), F.softmax(s_o, -1), reduction="batchmean")       # Eq. 4 img
                    + F.kl_div(F.log_softmax(s_u.T, -1), F.softmax(s_o.T, -1), reduction="batchmean"))  # Eq. 4 txt
            loss = c["l_rm"] * l_rm + c["l_fm"] * l_fm + c["l_cm"] * l_cm               # Eq. 5
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc["fm"].append(l_fm.item()), acc["rm"].append(l_rm.item()), acc["cm"].append(l_cm.item())
        if ep % 5 == 4 or ep == _epochs(hp) - 1:
            log(f"    ep{ep + 1:>2} L_FM={np.mean(acc['fm']):.3f} L_RM={np.mean(acc['rm']):.3f} "
                f"L_CM={np.mean(acc['cm']):.4f}")
    del teacher
    return model


# ============================================================
# DISPATCH
# ============================================================

def build_and_train(method, stage1_state, ds, f_idx, r_idx, seed, class_name, log, hp=PROTOCOL):
    """Returns the unlearned model. CLIPErase-protocol methods: full FT of merged float32 CLIP.
    Fisher and SUNO-P: the SUNO-paper definitions (suno/, baselines/), unchanged, on the Stage-1 LoRA model."""
    U.set_seed(seed)
    if method in FULL_FT_METHODS:
        model = full_ft_model(stage1_state, log)
        t0 = time.time()
        if method in ("ga", "graddiff", "kl"):
            run_gradient_baseline(method, model, ds, f_idx, r_idx, seed, hp, log)
        elif method == "emmn":
            run_emmn(model, ds, f_idx, r_idx, seed, hp, log)
        else:
            run_cliperase(model, ds, f_idx, r_idx, seed, hp, log)
        log(f"    trained in {time.time() - t0:.0f}s")
        return model
    model = model_from_state(stage1_state)
    if method == "original":
        return model
    if method == "fisher":
        from baselines import run_baseline
        return run_baseline("fisher", model, ds, f_idx, r_idx, None, seed)
    if method == "suno_p":
        from suno import config as C
        from suno.unlearn import run_suno
        return run_suno(model, ds, f_idx, np.array([], dtype=int), r_idx, seed, class_name, **C.DEFAULTS["suno"])
    raise ValueError(f"unknown method '{method}'")

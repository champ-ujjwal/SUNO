"""
CLIP + LoRA model helpers.

The defaults reproduce the original code exactly: OpenAI ``clip.load("ViT-B/32")``, HF peft LoRA with
r=8, lora_alpha=16, dropout 0.1, target_modules ["c_fc", "c_proj"] (MLP layers only), applied to both the
vision tower (``clip_model.visual``) and the text transformer (``clip_model.transformer``).

Options (all default to the original behaviour):
  * rank / alpha / dropout / target_modules  (LoRA-rank and placement ablations)
  * vision_blocks = "early" | "late" | [ids]  LoRA only in those ViT residual blocks of the vision tower
                    (early = first half, late = second half; via a peft regex on the module names)
  * backbone "RN50"  (resnet_backbone.py): vision LoRA on the 3 convolutions of every Bottleneck block,
                    text LoRA unchanged, BatchNorm kept in eval mode during training.

``fresh_model()`` builds a model with the settings of the last :func:`configure_model` call.
"""

import copy

import clip
import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from . import config as _cfg
from .data import coarse_prompts
from .utils import DEVICE, loader

RN50_VISION_TARGETS = r"layer\d\.\d+\.conv[123]"      # peft: re.fullmatch on module names (resnet_backbone.py)

MODEL_CFG = {
    "backbone": _cfg.BACKBONE,
    "lora_r": _cfg.LORA_R,
    "lora_alpha": _cfg.LORA_ALPHA,
    "lora_dropout": _cfg.LORA_DROPOUT,
    "target_modules": list(_cfg.LORA_TARGET_MODULES),
    "vision_blocks": None,
    "vision_target_modules": None,
}


def configure_model(backbone=_cfg.BACKBONE, lora_r=_cfg.LORA_R, lora_alpha=_cfg.LORA_ALPHA,
                    lora_dropout=_cfg.LORA_DROPOUT, target_modules=None, vision_blocks=None,
                    vision_target_modules=None):
    """Set the backbone / LoRA settings used by fresh_model() (and therefore by every Stage-1 and
    unlearning function). For backbone 'RN50' BatchNorm layers are frozen in eval mode, as in
    resnet_backbone.py."""
    MODEL_CFG.update(backbone=backbone, lora_r=int(lora_r), lora_alpha=lora_alpha,
                     lora_dropout=float(lora_dropout),
                     target_modules=list(target_modules) if target_modules is not None
                     else list(_cfg.LORA_TARGET_MODULES),
                     vision_blocks=vision_blocks,
                     vision_target_modules=list(vision_target_modules) if vision_target_modules is not None
                     else None)
    if backbone.upper().startswith("RN"):
        freeze_batchnorm()
    return dict(MODEL_CFG)


# ============================================================
# CLIP + LoRA (PAPERWORK/utils.py, PAPERWORK/lora.py)
# ============================================================

# from PAPERWORK/utils.py:load_clip (backbone configurable; resnet_backbone.py:load_clip_rn50)
def load_clip(device, backbone=None):
    model, preprocess = clip.load(backbone or MODEL_CFG["backbone"], device=device)
    return model, preprocess


# from PAPERWORK/utils.py:encode_with_grad
def encode_with_grad(model, images, texts, device, freeze_text=False):
    """Encodes images and text with optional text gradient freezing."""
    images = images.to(device)
    texts = clip.tokenize(texts, truncate=True).to(device)

    z_img = model.encode_image(images)

    if freeze_text:
        with torch.no_grad():
            z_txt = model.encode_text(texts)
    else:
        z_txt = model.encode_text(texts)

    # Unit normalization is required for CLIP similarity math
    z_img = z_img / z_img.norm(dim=-1, keepdim=True)
    z_txt = z_txt / z_txt.norm(dim=-1, keepdim=True)
    return z_img, z_txt


# from PAPERWORK/utils.py:encode_no_grad
def encode_no_grad(model, images, texts, device):
    """Utility for inference/evaluation."""
    with torch.no_grad():
        return encode_with_grad(model, images, texts, device, freeze_text=True)


def _block_ids(clip_model, vision_blocks):
    n = len(clip_model.visual.transformer.resblocks)          # 12 for ViT-B/32
    if vision_blocks == "early":
        return list(range(n // 2))
    if vision_blocks == "late":
        return list(range(n // 2, n))
    return sorted(int(b) for b in vision_blocks)


def _vision_block_regex(block_ids, target_modules):
    """peft regex selecting target_modules only inside the given ViT residual blocks."""
    blocks = "|".join(str(b) for b in block_ids)
    mods = "|".join(target_modules)
    return rf"transformer\.resblocks\.({blocks})\.mlp\.({mods})"


# from PAPERWORK/lora.py:apply_lora (rank / alpha / dropout / targets / blocks / backbone configurable)
def apply_lora(clip_model, r=None, lora_alpha=None, lora_dropout=None, target_modules=None,
               vision_blocks="__cfg__", backbone=None, vision_target_modules="__cfg__"):
    """Applies LoRA to both the Vision and Text encoders.
    vision_target_modules (None = target_modules, the original) changes only the ViT vision-tower LoRA
    (placement ablation, Table H7); the text LoRA always uses target_modules."""
    r = MODEL_CFG["lora_r"] if r is None else r
    lora_alpha = MODEL_CFG["lora_alpha"] if lora_alpha is None else lora_alpha
    lora_dropout = MODEL_CFG["lora_dropout"] if lora_dropout is None else lora_dropout
    target_modules = list(MODEL_CFG["target_modules"] if target_modules is None else target_modules)
    vision_blocks = MODEL_CFG["vision_blocks"] if vision_blocks == "__cfg__" else vision_blocks
    backbone = backbone or MODEL_CFG["backbone"]
    vision_tm = MODEL_CFG.get("vision_target_modules") if vision_target_modules == "__cfg__" else vision_target_modules
    vision_tm = target_modules if vision_tm is None else list(vision_tm)

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
    )
    if backbone.upper().startswith("RN"):
        # from resnet_backbone.py:apply_lora_rn50 -- the ViT targets would only hit the attention-pool c_proj,
        # whose weights CLIP reads directly, so LoRA goes on the Bottleneck convolutions instead.
        vision_config = LoraConfig(r=r, lora_alpha=lora_alpha, target_modules=RN50_VISION_TARGETS,
                                   lora_dropout=lora_dropout, bias="none")
        clip_model.visual = get_peft_model(clip_model.visual, vision_config)
        clip_model.transformer = get_peft_model(clip_model.transformer, LoraConfig(
            r=r, lora_alpha=lora_alpha, target_modules=target_modules, lora_dropout=lora_dropout, bias="none"))
        return clip_model
    if vision_blocks is not None:
        vision_config = LoraConfig(r=r, lora_alpha=lora_alpha,
                                   target_modules=_vision_block_regex(_block_ids(clip_model, vision_blocks),
                                                                      vision_tm),
                                   lora_dropout=lora_dropout, bias="none")
        clip_model.visual = get_peft_model(clip_model.visual, vision_config)
        clip_model.transformer = get_peft_model(clip_model.transformer, config)
        return clip_model
    if vision_tm != target_modules:   # vision-only placement (vision_target_modules); not used by default
        clip_model.visual = get_peft_model(clip_model.visual, LoraConfig(
            r=r, lora_alpha=lora_alpha, target_modules=vision_tm, lora_dropout=lora_dropout, bias="none"))
        clip_model.transformer = get_peft_model(clip_model.transformer, config)
        return clip_model
    # Wrap both sides of CLIP
    clip_model.visual = get_peft_model(clip_model.visual, config)
    clip_model.transformer = get_peft_model(clip_model.transformer, config)
    return clip_model


# from PAPERWORK/lora.py:set_trainable_stage
def set_trainable_stage(clip_model, train_vision_lora, train_text_lora):
    """Strictly controls which LoRA weights are updated."""
    # First, freeze everything
    for param in clip_model.parameters():
        param.requires_grad = False

    # Unfreeze Vision LoRA if requested
    if train_vision_lora:
        for name, param in clip_model.visual.named_parameters():
            if "lora_" in name:
                param.requires_grad = True

    # Unfreeze Text LoRA if requested
    if train_text_lora:
        for name, param in clip_model.transformer.named_parameters():
            if "lora_" in name:
                param.requires_grad = True


# from PAPERWORK/lora.py:get_trainable_parameters
def get_trainable_parameters(clip_model):
    return [param for param in clip_model.parameters() if param.requires_grad]


# ============================================================
# MODEL HELPERS (mia_evaluation.py)
# ============================================================

# from mia_evaluation.py:fresh_model
def fresh_model():
    m, _ = load_clip(DEVICE)
    return apply_lora(m).to(DEVICE)


# from mia_evaluation.py:model_from_state
def model_from_state(state):
    m = fresh_model()
    m.load_state_dict(state)
    return m


# from mia_evaluation.py:_teacher
def make_teacher(model):
    t = copy.deepcopy(model).eval()
    for p in t.parameters():
        p.requires_grad = False
    return t


_teacher = make_teacher          # original name


# from mia_evaluation.py:text_gallery
@torch.no_grad()
def text_gallery(model, ds):
    model.eval()   # deterministic: LoRA dropout off (training loops re-enable train())
    _, z = encode_no_grad(model, torch.zeros(1, 3, 224, 224), coarse_prompts(ds), DEVICE)
    return z.float()


# from mia_evaluation.py:image_embeddings
@torch.no_grad()
def image_embeddings(model, ds, idx, batch=256):
    model.eval()
    out = []
    for imgs, prompts, _ in tqdm(loader(ds, idx, batch, False), desc="embed", leave=False):
        z, _ = encode_no_grad(model, imgs, list(prompts), DEVICE)
        out.append(z.float().cpu())
    return torch.cat(out) if out else torch.zeros(0, 512)


# ============================================================
# RN50 SUPPORT (resnet_backbone.py)
# ============================================================

# from resnet_backbone.py:_bn_always_eval
def _bn_always_eval(self, mode=True):
    return torch.nn.Module.train(self, False)


def freeze_batchnorm():
    """resnet_backbone.py:main -- keep every BatchNorm in eval mode (frozen running statistics), otherwise
    forget-only batches would overwrite the running statistics of every class. Global monkey-patch."""
    torch.nn.modules.batchnorm._BatchNorm.train = _bn_always_eval


# from resnet_backbone.py:check_lora_is_active
def check_lora_is_active(log=print):
    """Assert that perturbing the image LoRA changes the image embedding (start-up check for RN50)."""
    m = fresh_model()
    m.eval()
    x = torch.randn(2, 3, 224, 224)
    z0, _ = encode_no_grad(m, x, ["a photo of apple"] * 2, DEVICE)
    n = 0
    with torch.no_grad():
        for name, p in m.visual.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.05)
                n += 1
    z1, _ = encode_no_grad(m, x, ["a photo of apple"] * 2, DEVICE)
    diff = float((z1.float() - z0.float()).abs().max())
    n_tr = sum(p.numel() for nme, p in m.visual.named_parameters() if "lora_" in nme)
    log(f"[{MODEL_CFG['backbone']}] image LoRA: {n} adapted layers, {n_tr:,} LoRA params; "
        f"perturbation changes embedding by {diff:.4f}")
    assert n > 0 and diff > 1e-3, "image LoRA has no effect on the image embedding"
    del m


def count_lora_parameters(model):
    """(vision, text) number of LoRA parameters."""
    v = sum(p.numel() for n, p in model.visual.named_parameters() if "lora_" in n)
    t = sum(p.numel() for n, p in model.transformer.named_parameters() if "lora_" in n)
    return v, t

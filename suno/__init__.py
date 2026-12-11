"""
SUNO: Selective Unlearning for Homonyms in Vision-Language Models (CLIP ViT-B/32 + LoRA).

Modules
    suno.config     defaults (= constants of the original code), YAML loader, path helpers (no torch)
    suno.utils      set_seed, Logger, loader/cycle/limited, smoke mode, DEVICE
    suno.data       HomonymDataset (exclude_classes), Cifar100, MergedCifar100, make_transform
    suno.model      CLIP loading, LoRA (rank / placement / RN50), encoders, embeddings
    suno.losses     forget_loss, contrastive_retain_loss, representation_preservation_loss
    suno.stage1     train_stage1, train_stage1_merge, get_stage1
    suno.discovery  clustering + elbow, prototype, forget-set discovery (single / gap rule)
    suno.unlearn    run_suno (Eq. 9)

Only suno.config is imported here so that the package can be inspected without torch.
"""

__version__ = "1.0.0"

from . import config  # noqa: F401

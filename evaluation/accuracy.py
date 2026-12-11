"""
Zero-shot accuracies.

Homonym18K
    The model classifies every test image over the coarse-prompt gallery "a photo of <coarse>" (15 coarse names,
    one per homonym). A prediction is correct iff it equals the image's coarse label (correctness from
    evaluation.features.attack_features: float64, logit scale 100; evaluation.precision: float32 instead uses
    float32_correct, the RN50 setting of Table D3).
        A_f = accuracy on the forget-sense test images
        A_t = accuracy on the target-retain-sense test images (other sense(s) of the same homonym)
        A_g = accuracy on the test images of all other homonyms (global retain)

CIFAR-100 (Table 2) and the synthetic homonyms (Table 3, Table C2)
    100-way (or merged-label) zero-shot classification with cosine similarity in float32.
        A_f = accuracy on the forget-class test images, A_g = accuracy on the remaining classes' test images.
"""

import numpy as np
import torch
import torch.nn.functional as F

from suno.model import image_embeddings, text_gallery

from .features import attack_features


# ============================================================
# HOMONYM18K
# ============================================================

@torch.no_grad()
def float32_correct(model, test_ds, test_sub):
    """Coarse zero-shot correctness of the RN50 bat ablation (Table D3): float32 argmax
    of normalised image embeddings @ text gallery (no logit scale, no float64). evaluation.precision: float32."""
    g = text_gallery(model, test_ds).cpu()
    z = F.normalize(image_embeddings(model, test_ds, test_sub), dim=-1)
    correct = ((z @ g.T).argmax(-1).numpy() == test_ds.coarse_targets[test_sub])
    return correct


def split_accuracies(correct, cls, forget_id, retain_id, homonym_ids):
    """correct / cls: per-test-image correctness and fine class id. retain_id may be a list of ids
    (multi-sense homonym: A_t over all retained senses together)."""
    retain_ids = retain_id if isinstance(retain_id, (list, tuple, np.ndarray)) else [retain_id]
    return {"A_f": float(correct[cls == forget_id].mean()),
            "A_t": float(correct[np.isin(cls, retain_ids)].mean()),
            "A_g": float(correct[~np.isin(cls, homonym_ids)].mean())}


def accuracies(model, test_ds, test_idx, forget_s, retain_s, homonym):
    """A_f / A_t / A_g of one model on the test images ``test_idx`` (normally all of them)."""
    _, correct = attack_features(model, test_ds, test_idx)
    cls = test_ds.targets[test_idx]
    homonym_ids = [test_ds.class_to_idx[c] for c in test_ds.classes if c.split("_")[0] == homonym]
    return {"A_f": float(correct[cls == test_ds.class_to_idx[forget_s]].mean()),
            "A_t": float(correct[cls == test_ds.class_to_idx[retain_s]].mean()),
            "A_g": float(correct[~np.isin(cls, homonym_ids)].mean())}


def per_class_accuracy(correct, cls, class_ids):
    """{class id: accuracy} (e.g. one A_t per retained sense of a multi-sense homonym)."""
    return {int(c): float(correct[cls == c].mean()) for c in class_ids}


# ============================================================
# CIFAR-100 (class-level) and merged-label CIFAR-100 (synthetic homonyms)
# ============================================================

@torch.no_grad()
def cifar_correct(model, ds, idx):
    """Per-image correctness of the zero-shot classifier over ds.coarse_names.
    ``ds.coarse_targets`` is the class for Cifar100 (100-way) and the merged label for MergedCifar100
    (synthetic homonyms)."""
    g = F.normalize(text_gallery(model, ds).cpu().float(), dim=-1)
    z = F.normalize(image_embeddings(model, ds, idx).float(), dim=-1)
    return (z @ g.T).argmax(1).numpy() == ds.coarse_targets[idx]


def cifar_split(train_ds, test_ds, forget, tr=None, te=None):
    """Index split (f_idx, r_idx, te_f, te_r) for forget class ``forget``."""
    tr = np.arange(len(train_ds)) if tr is None else tr
    te = np.arange(len(test_ds)) if te is None else te
    fc = train_ds.class_to_idx[forget]
    f_idx = tr[train_ds.targets[tr] == fc]
    r_idx = tr[train_ds.targets[tr] != fc]
    te_f, te_r = te[test_ds.targets[te] == fc], te[test_ds.targets[te] != fc]
    return f_idx, r_idx, te_f, te_r

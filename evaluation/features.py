"""
Per-sample black-box signals of the model's own zero-shot coarse classifier, and AUC helpers.

``attack_features`` is the single source of (a) the zero-shot correctness used for A_f / A_t / A_g on
Homonym18K, (b) the LiRA confidence phi and (c) the learned-attack features. It is computed in float64
log-space (logit scale 100 over the coarse-prompt gallery "a photo of <coarse>").
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from suno.model import image_embeddings, text_gallery

FEATURE_NAMES = ["loss", "p_true", "max_p", "entropy", "m_entropy", "margin", "cos_true"]


# from mia_evaluation.py:attack_features
@torch.no_grad()
def attack_features(model, ds, idx):
    """Per-sample black-box signals from the model's own zero-shot coarse classifier.
    Computed in float64 log-space: at logit scale 100, float32 softmax saturates
    (p_y == 1.0 exactly), which zeroes the loss signal and makes Mentr NaN/inf."""
    model.eval()
    g = text_gallery(model, ds).cpu().double()
    z = F.normalize(image_embeddings(model, ds, idx).double(), dim=-1)
    cos = z @ g.T
    logits = 100.0 * cos
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    y = torch.as_tensor(ds.coarse_targets[idx])
    ar = torch.arange(len(y))
    others = torch.ones_like(p, dtype=torch.bool)
    others[ar, y] = False
    # CE without saturation: loss = log(1 + sum_{j!=y} exp(l_j - l_y)) = softplus(s)
    s = torch.logsumexp((logits - logits[ar, y][:, None]).masked_fill(~others, float("-inf")), -1)
    loss = F.softplus(s)                                                  # cross-entropy
    logp_y = -loss
    p_y = p[ar, y]
    # log(1 - p_c): log1p(-p) is exact for small p; for p >= 0.5 use log(sum_{j!=c} p_j)
    log1m_lse = torch.stack([torch.logsumexp(logp.masked_fill(
        F.one_hot(torch.full((len(y),), c), logp.size(1)).bool(), float("-inf")), -1)
        for c in range(logp.size(1))], 1)
    log1m_p = torch.where(p < 0.5, torch.log1p(-p.clamp(max=0.5)), log1m_lse)
    log1m_p[ar, y] = -F.softplus(-s)          # log(1 - p_y) = log sigmoid(s), exact for all s
    ent = -(p * logp).sum(-1)
    m_ent = -log1m_p[ar, y].exp() * logp_y - (p * log1m_p).masked_fill(~others, 0.0).sum(-1)   # Song & Mittal
    margin = logits[ar, y] - logits.masked_fill(~others, float("-inf")).max(-1).values
    feats = torch.stack([loss, p_y, p.max(-1).values, ent, m_ent, margin, cos[ar, y]], 1).numpy()
    assert np.isfinite(feats).all(), "non-finite attack features"
    correct = (logits.argmax(-1) == y).numpy()
    return feats, correct


# from mia_evaluation.py:auc_with_ci
def auc_with_ci(scores_in, scores_out, rng, n_boot=1000):
    y = np.r_[np.ones(len(scores_in)), np.zeros(len(scores_out))]
    s = np.r_[scores_in, scores_out]
    auc = roc_auc_score(y, s)
    boots = []
    for _ in range(n_boot):
        a = rng.choice(scores_in, len(scores_in))
        b = rng.choice(scores_out, len(scores_out))
        boots.append(roc_auc_score(y, np.r_[a, b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


# from mia_evaluation.py:best_balanced_acc
def best_balanced_acc(scores_in, scores_out):
    y = np.r_[np.ones(len(scores_in)), np.zeros(len(scores_out))]
    fpr, tpr, _ = roc_curve(y, np.r_[scores_in, scores_out])
    return float(0.5 + np.max(np.abs(tpr - fpr)) / 2)     # direction-agnostic


# from mia_evaluation.py:tpr_at_fpr
def tpr_at_fpr(scores_in, scores_out, target=0.05):
    y = np.r_[np.ones(len(scores_in)), np.zeros(len(scores_out))]
    fpr, tpr, _ = roc_curve(y, np.r_[scores_in, scores_out])
    return float(np.interp(target, fpr, tpr))

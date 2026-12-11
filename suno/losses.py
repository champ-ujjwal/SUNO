"""SUNO loss terms (PAPERWORK/loss.py, active versions only)."""

import torch
import torch.nn.functional as F


# from PAPERWORK/loss.py:forget_loss
def forget_loss(z_img_new, z_txt):
    """Pushes image features to be orthogonal to the text concept."""
    sim = (z_img_new * z_txt).sum(dim=-1)
    return (sim ** 2).mean()


# from PAPERWORK/loss.py:contrastive_retain_loss
def contrastive_retain_loss(z_img, z_txt):
    """Standard InfoNCE loss for Stage 1 Alignment."""
    # 100.0 is the approximate equivalent of exp(model.logit_scale)
    logits = (100.0 * z_img @ z_txt.T)
    labels = torch.arange(len(logits)).to(logits.device)
    return F.cross_entropy(logits, labels)


def representation_preservation_loss(z_ft, z_orig):
    """App. C.1 L_ref = 1/N sum_i ||z_ft_i - z_i||_2^2 (normalised embeddings; sum over dims, mean over batch).
    Same form as the SUNO retention term of mia_evaluation.py:run_suno."""
    return ((z_ft.float() - z_orig.float()) ** 2).sum(-1).mean()

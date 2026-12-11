"""
Data hygiene for membership inference (mia_evaluation.py:build_clean_pools).

An image is eligible for MIA evaluation (member or non-member) only if it has no exact copy (md5) and no near
duplicate (cosine >= 0.95 between pre-trained CLIP image embeddings) anywhere else in train U test, and it is not
a forget exemplar. The criterion is symmetric for members and non-members. Cached in <out_dir>/dedup_cache.npz
(never in smoke mode).
"""

import glob
import hashlib
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from suno import utils as _u
from suno.model import fresh_model, image_embeddings
from suno.utils import DEVICE

NEAR_DUP_COS = 0.95


# from mia_evaluation.py:md5
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# from mia_evaluation.py:build_clean_pools
#   EXEMPLAR_DIR.format(sense=f"{HOMONYM}_*") -> ``exemplar_glob`` (a glob of exemplar folders, e.g.
#   "<exemplar_root>/apple_*"; None = no exemplar files, as mia_all_homonyms.py), NEAR_DUP_COS -> argument.
def build_clean_pools(train_ds, test_ds, train_sub, test_sub, out_dir, log, exemplar_glob=None,
                      near_dup_cos=NEAR_DUP_COS):
    """Returns boolean masks (over train_sub / test_sub) of samples safe for MIA."""
    cache = os.path.join(out_dir, "dedup_cache.npz")
    if os.path.exists(cache) and not _u.SMOKE:
        d = np.load(cache)
        if len(d["train_ok"]) == len(train_sub) and len(d["test_ok"]) == len(test_sub):
            log(f"  [dedup] loaded {cache}")
            return d["train_ok"], d["test_ok"]

    tr_h = np.array([md5(train_ds.paths[i]) for i in tqdm(train_sub, desc="md5 train", leave=False)])
    te_h = np.array([md5(test_ds.paths[i]) for i in tqdm(test_sub, desc="md5 test", leave=False)])
    ex_h = {md5(p) for d in (glob.glob(exemplar_glob) if exemplar_glob else []) for p in glob.glob(d + "/*")}

    # Symmetric criterion for members AND non-members: an image is eligible only if it has
    # no exact (md5) copy and no near duplicate (raw-CLIP cos >= NEAR_DUP_COS) anywhere else
    # in train U test. (A one-sided filter would keep only atypical non-members.)
    raw = fresh_model()
    raw.eval()
    z = torch.cat([F.normalize(image_embeddings(raw, train_ds, train_sub), dim=-1),
                   F.normalize(image_embeddings(raw, test_ds, test_sub), dim=-1)]).to(DEVICE)
    n = len(z)
    nn_cos = torch.empty(n)
    for i in range(0, n, 1024):
        sims = z[i:i + 1024] @ z.T
        rows = torch.arange(i, min(i + 1024, n), device=sims.device)
        sims[rows - i, rows] = -1.0                       # exclude self
        nn_cos[i:i + 1024] = sims.max(1).values.cpu()
    nn_cos = nn_cos.numpy()
    del raw, z
    torch.cuda.empty_cache()

    all_h = np.r_[tr_h, te_h]
    uniq, counts = np.unique(all_h, return_counts=True)
    dup_md5 = np.isin(all_h, uniq[counts > 1])
    is_ex = np.isin(all_h, list(ex_h))
    near = nn_cos >= near_dup_cos
    ok = ~dup_md5 & ~near & ~is_ex
    train_ok, test_ok = ok[:len(train_sub)], ok[len(train_sub):]
    nt = len(train_sub)
    log(f"  [dedup] train removed {int((~train_ok).sum())}/{nt} (md5 {int(dup_md5[:nt].sum())}, "
        f"near {int(near[:nt].sum())}); test removed {int((~test_ok).sum())}/{len(test_ok)} "
        f"(md5 {int(dup_md5[nt:].sum())}, near {int(near[nt:].sum())}); "
        f"median NN-cos train {np.median(nn_cos[:nt][train_ok]):.3f} vs test {np.median(nn_cos[nt:][test_ok]):.3f}")
    if not _u.SMOKE:
        os.makedirs(out_dir, exist_ok=True)
        np.savez(cache, train_ok=train_ok, test_ok=test_ok, nn_cos=nn_cos)
    return train_ok, test_ok

"""
Sense Discovery Module (Sec. 4, Eq. 3-5; Sec. 7.7).

* run_clustering / select_k_by_elbow : the clustering algorithms of Table 10 (K-Means++, BIRCH, spectral,
  agglomerative Ward), K chosen by the elbow (KneeLocator) of the within-cluster SSE over K = 1..8.
* build_prototype : c*_f = mean of the L2-normalised embeddings of M exemplars (Eq. 4).
* suno_discover_forget_set : K-Means++ + elbow K, forget cluster = centroid nearest to c*_f (Eq. 5).
  Optional: fixed (over-estimated) K and the gap-based multi-cluster rule of Sec. 7.7.
* suno_discover_forget_set_from_indices : the same with exemplars given as dataset indices
  (membership inference, Table 12: 5 random clean forget-sense TEST images).
* discover_senses : the clustering-ablation version with post-hoc ARI / NMI / silhouette / purity / coverage.
"""

import glob
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from kneed import KneeLocator
from PIL import Image
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans, SpectralClustering
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from . import config as _cfg
from .model import encode_no_grad, image_embeddings
from .utils import DEVICE

K_RANGE = list(_cfg.K_RANGE)             # K = 1..8 (as in Fig. 4)
FALLBACK_K = _cfg.FALLBACK_K             # used only if no elbow is detected (logged)

ALL_METHODS = ["kmeans_pp", "birch", "spectral", "agglomerative_ward"]

METHOD_DISPLAY = {
    "kmeans_pp": "K-Means++",
    "birch": "BIRCH",
    "spectral": "Spectral Clustering",
    "agglomerative_ward": "Agglomerative (Ward)",
}

ELBOW_OBJECTIVE = {m: "Within-cluster SSE" for m in ALL_METHODS}


# ============================================================
# CLUSTERING ALGORITHMS
# Each returns (labels, objective) for a given K.
# X is L2-normalised CLIP image embeddings (n x d).
# ============================================================

def within_cluster_sse(X, labels):
    sse = 0.0
    for c in np.unique(labels):
        Xc = X[labels == c]
        sse += float(((Xc - Xc.mean(0)) ** 2).sum())
    return sse


def run_clustering(method, X, k, seed):
    if method == "kmeans_pp":
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(X)
        return km.labels_, float(km.inertia_)

    if k == 1:   # graph/hierarchical methods are degenerate at K=1
        labels = np.zeros(len(X), dtype=int)
        return labels, within_cluster_sse(X, labels)

    if method == "birch":
        labels = Birch(n_clusters=k, threshold=0.2, branching_factor=50).fit_predict(X)
    elif method == "spectral":
        affinity = np.clip(X @ X.T, 0.0, None)          # cosine affinity, non-negative
        labels = SpectralClustering(
            n_clusters=k, affinity="precomputed", assign_labels="kmeans", random_state=seed,
        ).fit_predict(affinity)
    elif method == "agglomerative_ward":
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    else:
        raise ValueError(f"Unknown method '{method}'")

    return labels, within_cluster_sse(X, labels)


def select_k_by_elbow(method, X, seed, out_dir, log, plot=True, k_range=None, fallback_k=None, homonym=""):
    k_range = list(K_RANGE if k_range is None else k_range)
    fallback_k = FALLBACK_K if fallback_k is None else fallback_k
    objectives = []
    for k in k_range:
        _, obj = run_clustering(method, X, k, seed)
        objectives.append(obj)

    kl = KneeLocator(k_range, objectives, curve="convex", direction="decreasing")
    elbow_found = kl.elbow is not None
    k_star = int(kl.elbow) if elbow_found else fallback_k
    if not elbow_found:
        log(f"  [WARN] No elbow detected for {method}; falling back to K={fallback_k}")

    if plot:
        os.makedirs(out_dir, exist_ok=True)
        plt.figure(figsize=(6, 4))
        plt.plot(k_range, objectives, "o-", color="tab:blue", label=ELBOW_OBJECTIVE[method])
        plt.axvline(k_star, ls="--", color="tab:red", label=f"Elbow K = {k_star}")
        plt.xlabel("Number of clusters (K)")
        plt.ylabel(ELBOW_OBJECTIVE[method])
        plt.title(f"Elbow: {METHOD_DISPLAY[method]} ('{homonym}')")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"elbow_{method}.pdf"))
        plt.close()

    return k_star, elbow_found, objectives


# ============================================================
# PROTOTYPE (Eq. 4) AND FORGET-CLUSTER SELECTION (Eq. 5, Sec. 7.7)
# ============================================================

def exemplar_paths(exemplar_dir, num_exemplars=_cfg.NUM_EXEMPLARS):
    """First ``num_exemplars`` images of ``exemplar_dir`` in lexicographic order."""
    paths = sorted(p for e in ("*.jpg", "*.jpeg", "*.png")
                   for p in glob.glob(os.path.join(exemplar_dir, e)))[:num_exemplars]
    if not paths:
        raise FileNotFoundError(f"No exemplars in '{exemplar_dir}'")
    return paths


@torch.no_grad()
def build_prototype(model, transform, exemplar_dir, homonym, num_exemplars=_cfg.NUM_EXEMPLARS):
    """Eq. 4: c*_f = mean of the L2-normalised embeddings of the first M exemplars (not re-normalised).
    Returns (c_f as a numpy vector, list of exemplar paths)."""
    paths = exemplar_paths(exemplar_dir, num_exemplars)
    ex = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    z_ex, _ = encode_no_grad(model, ex, [f"a photo of {homonym}"] * len(ex), DEVICE)
    c_f = F.normalize(z_ex.float().cpu(), dim=-1).numpy().mean(0)
    return c_f, paths


def centroid_distances(X, labels, c_f, normalize=False):
    """Squared Euclidean distance d_k = ||c*_f - mu_k||^2 for every cluster (Eq. centroid_distance).
    normalize=False: raw centroids and prototype (default); True: both L2-normalised
    (Table 11 configs). Returns (cluster ids, distances)."""
    ids = np.unique(labels)
    mu = np.stack([X[labels == c].mean(0) for c in ids])
    if normalize:
        mu = mu / np.linalg.norm(mu, axis=1, keepdims=True)
        c_f = c_f / np.linalg.norm(c_f)
    return ids, ((mu - c_f) ** 2).sum(1)


def select_forget_clusters(dist, rule="single", k_max=None):
    """Positions (into dist) of the forget clusters.
    single: argmin_k d_k (Eq. 5). gap: the r* closest clusters, r* = argmax_r d_(r+1) - d_(r) (Sec. 7.7).
    k_max (optional) caps r*; None = no cap (default)."""
    if rule == "single" or len(dist) < 2:
        return [int(np.argmin(dist))]
    if rule != "gap":
        raise ValueError(f"unknown selection rule '{rule}'")
    order = np.argsort(dist)
    r = int(np.argmax(np.diff(dist[order]))) + 1
    if k_max is not None:
        r = min(r, int(k_max))
    return sorted(int(c) for c in order[:r])


def kover_select(X, proto, k, rule, random_state=0):
    """Selection of the over-estimated-K ablation. X: L2-normalised embeddings, proto: prototype (it is
    re-normalised here).
    Returns (labels, squared distances per cluster, selected cluster ids)."""
    proto = proto / np.linalg.norm(proto)
    lab = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state).fit(X.astype(np.float64)).labels_
    cents = [X[lab == c].mean(0) / np.linalg.norm(X[lab == c].mean(0)) for c in range(k)]
    dist = np.array([float(np.sum((proto - c) ** 2)) for c in cents])     # squared, Eq. centroid_distance
    return lab, dist, select_forget_clusters(dist, rule)


def _cluster_and_select(X, c_f, seed, log, method, k, k_range, fallback_k, rule, k_max, normalize_centroids):
    if normalize_centroids and k is not None and method == "kmeans_pp":
        # over-estimated-K ablation (Table 11): float64 K-Means++, random_state 0 independent of the seed;
        # k_max (default None) caps r* afterwards
        labels, dist, pos = kover_select(X, c_f, int(k), rule, random_state=0)
        if k_max is not None:
            pos = select_forget_clusters(dist, rule, k_max)
        return int(k), labels, np.asarray(pos, dtype=int)     # cluster ids 0..k-1 == positions in dist
    if k is None:
        k, _, _ = select_k_by_elbow(method, X, seed, ".", log, plot=False, k_range=k_range, fallback_k=fallback_k)
    labels, _ = run_clustering(method, X, k, seed)
    ids, dist = centroid_distances(X, labels, c_f, normalize=normalize_centroids)
    sel = ids[select_forget_clusters(dist, rule, k_max)]
    return k, labels, sel


@torch.no_grad()
def suno_discover_forget_set(model, ds, homonym_idx, forget_sense, transform, seed, log, homonym=None,
                             exemplar_dir=None, num_exemplars=_cfg.NUM_EXEMPLARS, method=_cfg.DISCOVERY_METHOD,
                             k=None, k_range=None, fallback_k=None, rule="single", k_max=None,
                             normalize_centroids=False):
    """Sense Discovery Module: K-Means++ with elbow-selected K, prototype matching (Eq. 3-5).

    homonym      : coarse label (prompt of the exemplars); default = prefix of forget_sense.
    exemplar_dir : folder with the forget exemplars (first num_exemplars sorted files are used).
    k            : None -> elbow over k_range; int -> fixed (e.g. over-estimated) K.
    rule, k_max  : forget-cluster rule, see select_forget_clusters.
    Ground-truth labels are used only for the logged purity.
    Returns (forget_idx, target_idx, info)."""
    homonym = homonym or forget_sense.split("_")[0]
    if exemplar_dir is None:
        raise ValueError("exemplar_dir is required (e.g. suno.config.exemplar_dir(cfg, forget_sense))")
    model.eval()
    X = F.normalize(image_embeddings(model, ds, homonym_idx), dim=-1).numpy()
    c_f, _ = build_prototype(model, transform, exemplar_dir, homonym, num_exemplars)
    k, labels, sel = _cluster_and_select(X, c_f, seed, log, method, k, k_range, fallback_k, rule, k_max,
                                         normalize_centroids)
    in_f = np.isin(labels, sel)
    forget = homonym_idx[in_f]
    target = homonym_idx[~in_f]
    gt = ds.targets[forget] == ds.class_to_idx[forget_sense]
    log(f"  SUNO discovery: K={k}, |D_f|={len(forget)} (purity {100 * gt.mean():.1f}%), |D_t|={len(target)}"
        + (f", rule={rule} clusters={len(sel)}" if rule != "single" else ""))
    info = {"k": int(k), "size_forget": int(len(forget)), "purity": float(100 * gt.mean())}
    if rule != "single":
        info.update(rule=rule, r_star=int(len(sel)))
    return forget, target, info


@torch.no_grad()
def suno_discover_forget_set_from_indices(model, comb, homonym_idx, ex_idx, forget_s, seed, log,
                                          method=_cfg.DISCOVERY_METHOD, k=None, k_range=None, fallback_k=None,
                                          rule="single", k_max=None, normalize_centroids=False):
    """As suno_discover_forget_set, but the M exemplars are images of ``comb`` given by ``ex_idx``
    (e.g. 5 random clean forget-sense test images). Returns (forget_idx, target_idx, info)."""
    model.eval()
    X = F.normalize(image_embeddings(model, comb, homonym_idx), dim=-1).numpy()
    c_f = F.normalize(image_embeddings(model, comb, ex_idx), dim=-1).numpy().mean(0)
    k, labels, sel = _cluster_and_select(X, c_f, seed, log, method, k, k_range, fallback_k, rule, k_max,
                                         normalize_centroids)
    in_f = np.isin(labels, sel)
    df, dt = homonym_idx[in_f], homonym_idx[~in_f]
    purity = 100 * float((comb.targets[df] == comb.class_to_idx[forget_s]).mean())
    log(f"  SUNO discovery: K={k}, |D_f|={len(df)} (purity {purity:.1f}%), |D_t|={len(dt)}"
        + (f", rule={rule} clusters={len(sel)}" if rule != "single" else ""))
    info = {"k": int(k), "purity": purity, "size_forget": int(len(df))}
    if rule != "single":
        info.update(rule=rule, r_star=int(len(sel)))
    return df, dt, info


def sample_exemplar_indices(ds, candidates, senses, seed, n_ex=_cfg.NUM_EXEMPLARS):
    """M random exemplars per sense drawn from ``candidates`` (indices into ds, e.g. clean test images),
    RNG 1234 + seed, senses visited in the given order. Returns {sense: sorted index array}."""
    rng = np.random.RandomState(1234 + seed)
    exemplars = {}
    for c in senses:
        cand = candidates[ds.targets[candidates] == ds.class_to_idx[c]]
        exemplars[c] = np.sort(rng.choice(cand, min(n_ex, len(cand) - 1), replace=False))
    return exemplars


# ============================================================
# CLUSTERING-ABLATION DISCOVERY (with post-hoc cluster metrics)
# ============================================================

@torch.no_grad()
def extract_image_embeddings(model, dataset, indices, batch=128, num_workers=4):
    model.eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=batch, shuffle=False, num_workers=num_workers)
    feats = []
    for imgs, prompts, _ in tqdm(loader, desc="Embedding D_h", leave=False):
        z, _ = encode_no_grad(model, imgs, list(prompts), DEVICE)
        feats.append(z.float().cpu())
    return F.normalize(torch.cat(feats), dim=-1).numpy()


@torch.no_grad()
def exemplar_prototype(model, transform, num_exemplars, exemplar_dir, prompt):
    """Eq. 4: c*_f = mean of L2-normalised exemplar embeddings."""
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in glob.glob(os.path.join(exemplar_dir, ext))
    )[:num_exemplars]
    if not paths:
        raise FileNotFoundError(f"No exemplars in '{exemplar_dir}'")
    imgs = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    z, _ = encode_no_grad(model, imgs, [prompt] * len(imgs), DEVICE)
    z = F.normalize(z.float().cpu(), dim=-1).numpy()
    return z.mean(0), len(paths)


def discover_senses(method, model, train_ds, transform, seed, out_dir, log, plot, homonym, forget_sense,
                    exemplar_dir, num_exemplars=_cfg.NUM_EXEMPLARS, k_range=None, fallback_k=None):
    homonym_ids = {train_ds.class_to_idx[c] for c in train_ds.classes if c.split("_")[0] == homonym}
    forget_sense_id = train_ds.class_to_idx[forget_sense]
    homonym_idx = [i for i, y in enumerate(train_ds.targets) if y in homonym_ids]
    global_idx = [i for i, y in enumerate(train_ds.targets) if y not in homonym_ids]
    gt_forget = np.array(
        [train_ds.targets[i] == forget_sense_id for i in homonym_idx], dtype=int
    )

    X = extract_image_embeddings(model, train_ds, homonym_idx)

    t0 = time.time()
    k_star, elbow_found, curve = select_k_by_elbow(method, X, seed, out_dir, log, plot,
                                                   k_range=k_range, fallback_k=fallback_k, homonym=homonym)
    labels, _ = run_clustering(method, X, k_star, seed)
    cluster_time = time.time() - t0

    # Eq. 5: forget cluster = centroid nearest to exemplar prototype
    c_f, m_used = exemplar_prototype(model, transform, num_exemplars, exemplar_dir, f"a photo of {homonym}")
    cluster_ids = np.unique(labels)
    centroids = np.stack([X[labels == c].mean(0) for c in cluster_ids])
    k_forget = int(cluster_ids[np.argmin(((centroids - c_f[None]) ** 2).sum(1))])
    in_forget = labels == k_forget

    forget_idx = [homonym_idx[j] for j in np.where(in_forget)[0]]
    target_idx = [homonym_idx[j] for j in np.where(~in_forget)[0]]

    # ---- post-hoc cluster quality (ground truth used only here) ----
    n_found = len(cluster_ids)
    sil = float(silhouette_score(X, labels)) if n_found > 1 else float("nan")
    tp = int((in_forget & (gt_forget == 1)).sum())
    purity = 100.0 * tp / max(int(in_forget.sum()), 1)
    coverage = 100.0 * tp / max(int(gt_forget.sum()), 1)

    stats = {
        "k_selected": k_star,
        "k_found": n_found,
        "elbow_found": elbow_found,
        "elbow_curve": curve,
        "num_exemplars": m_used,
        "silhouette": sil,
        "ari": float(adjusted_rand_score(gt_forget, labels)),
        "nmi": float(normalized_mutual_info_score(gt_forget, labels)),
        "purity": purity,
        "coverage": coverage,
        "contamination": 100.0 - purity,
        "size_forget": len(forget_idx),
        "size_target_retain": len(target_idx),
        "size_global_retain": len(global_idx),
        "cluster_time_sec": cluster_time,
    }

    log(f"  K* = {k_star} (elbow found: {elbow_found}) | clusters found = {n_found}")
    log(f"  Silhouette {sil:.4f} | ARI {stats['ari']:.3f} | NMI {stats['nmi']:.3f}")
    log(f"  Purity {purity:.2f} | Coverage {coverage:.2f} | Contamination {100 - purity:.2f}")
    log(f"  |D_f| / |D_t| / |D_g| = {len(forget_idx)} / {len(target_idx)} / {len(global_idx)}")

    return forget_idx, target_idx, global_idx, stats

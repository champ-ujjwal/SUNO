"""
Membership inference over all homonyms with shared-shadow LiRA (Carlini et al., S&P 2022), from
mia_all_homonyms.py and the helpers it uses from mia_shadow.py / mia_evaluation.py.

Setting (mia_all_homonyms.py)
    Senses       : the 30 senses of NewHomonym100 without bat_baseball (15 two-sense homonyms).
    Clean pools  : evaluation.dedup.build_clean_pools (no exemplar folders: same rule for every sense).
    Exemplars    : M = 5 random clean forget-sense TEST images per sense (RNG 1234 + seed), removed from the
                   non-members and from the attacker pool (suno.discovery.sample_exemplar_indices).
    Members      : clean forget-sense training images; non-members: clean forget-sense test images.
    Attacker pool: all clean train + test images of the 30 senses minus the exemplars.
    Shadows      : K = 16 Stage-1 models (same recipe and epochs as the target), each trained on the target's
                   never-evaluated near-duplicate training images ("dirty", always IN) + a balanced random half of
                   the pool (each pool image IN for exactly K/2 shadows; mask RNG 7_000_003, shadow seed
                   7_000_003 + s). One set of shadows calibrates every homonym and every method.
    phi(x)       : log(p_y / (1 - p_y)) of the coarse zero-shot classifier (stable float64 computation).
    Offline LiRA (primary): s(x) = (phi_T(x) - mu_out(x)) / s_out
    Online LiRA (secondary): log N(phi_T; mu_in, s_in^2) - log N(phi_T; mu_out, s_out^2)
                   (per-image means, global variances).
    MIA-AUC      : sense-stratified AUC (only within-sense member/non-member pairs, weighted by #pairs) with a
                   bootstrap CI that resamples within each sense (500 resamples); 50 = random guessing.

Staged use from a script
    pools  = build_clean_pools(...)                     (evaluation.dedup)
    lira   = prepare_lira(train_ds, test_ds, train_sub, test_sub, train_ok, test_ok, seed, log)
    phis, in_mask = train_shadows(lira["comb"], lira["pool"], lira["dirty"], k, epochs, out_dir, log,
                                  only=[...], staged=True)   # one call per GPU / shard
    phis, in_mask = train_shadows(..., must_exist=True)       # load all shadows later
    run    = evaluate_target(model, lira, phis, in_mask, forget_s, retain_s, homonym, seed)
    rows   = write_table(load_runs(out_dir), senses, out_dir, log, epochs)
"""

import glob
import json
import os
import time

import numpy as np
import torch

from suno import config as _cfg
from suno import utils as _u
from suno.data import concat_datasets
from suno.discovery import sample_exemplar_indices
from suno.model import model_from_state
from suno.stage1 import train_stage1

from . import METHOD_DISPLAY
from .accuracy import split_accuracies
from .features import attack_features, auc_with_ci

N_SHADOWS = 16                      # mia_all_homonyms.py --shadows default
SHADOW_SEED = 7_000_003             # mask RNG; shadow s uses seed SHADOW_SEED + s (never a target seed)
N_BOOT_STRATIFIED = 500
METHODS = ["original", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno", "retrain"]
TABLE_ORDER = ["original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]


# ============================================================
# CONFIDENCE  phi = log(p_y / (1 - p_y))
# ============================================================

# from mia_shadow.py:phi_and_correct
def phi_and_correct(model, comb, idx):
    """phi from the float64 log-space CE of attack_features: CE = softplus(t) with
    t = log((1-p_y)/p_y), hence phi = -t = -log(expm1(CE)), computed stably."""
    f, correct = attack_features(model, comb, idx)
    ce = np.maximum(f[:, 0], 1e-300)
    t = ce + np.log(-np.expm1(-ce))          # = log(expm1(ce)) without overflow
    phi = -t
    assert np.isfinite(phi).all()
    return phi, correct


# ============================================================
# LiRA
# ============================================================

# from mia_all_homonyms.py:lira_scores
def lira_scores(phi_t, phis, in_mask):
    """phi_t: (n,) target phi; phis: (K, n) shadow phi; in_mask: (K, n) shadow trained on image.
    Returns (online, offline) scores. Global variances; per-image means."""
    out_m, in_m = ~in_mask, in_mask
    cnt_out, cnt_in = out_m.sum(0), in_m.sum(0)
    assert (cnt_out > 0).all() and (cnt_in > 0).all(), "an image is never IN / never OUT -- add shadows"
    mu_out = (phis * out_m).sum(0) / cnt_out
    mu_in = (phis * in_m).sum(0) / cnt_in
    s_out = np.sqrt(((phis - mu_out) ** 2 * out_m).sum() / max(out_m.sum() - out_m.shape[1], 1))
    s_in = np.sqrt(((phis - mu_in) ** 2 * in_m).sum() / max(in_m.sum() - in_m.shape[1], 1))
    s_out, s_in = max(s_out, 1e-6), max(s_in, 1e-6)
    ll = lambda x, mu, s: -0.5 * ((x - mu) / s) ** 2 - np.log(s)
    online = ll(phi_t, mu_in, s_in) - ll(phi_t, mu_out, s_out)
    offline = (phi_t - mu_out) / s_out
    return online, offline


# ============================================================
# ATTACK SETUP (pools, exemplars, evaluation sets)
# ============================================================

# from mia_all_homonyms.py:main (set-up block after build_clean_pools)
def prepare_lira(train_ds, test_ds, train_sub, test_sub, train_ok, test_ok, seed, log, senses=None,
                 n_ex=_cfg.NUM_EXEMPLARS):
    """Combined dataset, exemplars, attacker pool, evaluation sets and 'dirty' images.

    train_ds / test_ds: HomonymDataset with bat_baseball already excluded. train_sub / test_sub: the image
    subsets used (normally every image of ``senses``). Indices in the returned dict are into ``comb``
    (train images first, test image i -> ntr + i)."""
    comb = concat_datasets(train_ds, test_ds)
    ntr = len(train_ds)
    senses = list(train_ds.classes) if senses is None else list(senses)
    clean_tr, clean_te = train_sub[train_ok], ntr + test_sub[test_ok]          # combined indices

    # exemplars: 5 random clean forget-sense test images per sense (removed from non-members & pool)
    exemplars = sample_exemplar_indices(comb, clean_te, senses, seed, n_ex)
    ex_all = np.concatenate(list(exemplars.values()))
    pool = np.sort(np.setdiff1d(np.r_[clean_tr, clean_te], ex_all))
    evalsets = {c: {"mem": clean_tr[comb.targets[clean_tr] == train_ds.class_to_idx[c]],
                    "non": np.setdiff1d(clean_te[comb.targets[clean_te] == train_ds.class_to_idx[c]], ex_all)}
                for c in senses}
    for c, e in evalsets.items():
        assert len(e["mem"]) and len(e["non"]), f"empty evaluation set for {c}"
    log(f"  attacker pool {len(pool)} images | members {sum(len(e['mem']) for e in evalsets.values())}, "
        f"non-members {sum(len(e['non']) for e in evalsets.values())} over {len(senses)} senses")

    dirty = np.setdiff1d(train_sub, clean_tr)                  # trained on by the target, never evaluated
    log(f"  target trains on {len(train_sub)} images; each shadow on {len(dirty)} (always IN) + "
        f"{len(pool) // 2} (random half of pool) = {len(dirty) + len(pool) // 2}")
    return {"comb": comb, "ntr": ntr, "senses": senses, "clean_tr": clean_tr, "clean_te": clean_te,
            "exemplars": exemplars, "pool": pool, "evalsets": evalsets, "dirty": dirty,
            "test_comb": ntr + test_sub}


# ============================================================
# SHADOW MODELS
# ============================================================

def shadow_masks(n_pool, k):
    """Balanced IN/OUT design (Carlini et al.): every pool image IN for exactly K/2 shadows. (K, n_pool) bool."""
    rng = np.random.RandomState(SHADOW_SEED)
    return np.argsort(rng.rand(k, n_pool), axis=0) < k // 2


# from mia_all_homonyms.py:shadows (M.train_stage1 -> suno.stage1.train_stage1 with lr / batch arguments)
def train_shadows(comb, pool, dirty, k, epochs, out_dir, log, only=None, staged=False, must_exist=False,
                  lr=_cfg.STAGE1_LR, batch=_cfg.STAGE1_BATCH):
    """Train K shadows (cached one by one in <out_dir>/shadows/shadow<s>_e<epochs>.npz). Each trains on the
    target's never-evaluated (near-duplicate) training images `dirty` (always IN, as for the target) + a
    balanced random half of the pool. ``only``: train/load only these shadow ids (multi-GPU sharding).
    ``staged``: cache even in smoke mode. ``must_exist``: only load (assert every cache file exists).
    Returns phis (K, |pool|), in_mask (K, |pool|)."""
    # balanced design (Carlini et al.): every image is IN for exactly K/2 shadows, OUT for the other K/2
    mask_all = shadow_masks(len(pool), k)                                     # (K, |pool|)
    phis, masks = [], []
    cache = staged or not _u.SMOKE
    os.makedirs(os.path.join(out_dir, "shadows"), exist_ok=True)
    for s in range(k):
        if only is not None and s not in only:
            continue
        path = os.path.join(out_dir, "shadows", f"shadow{s}_e{epochs}.npz")
        assert not must_exist or os.path.exists(path), f"missing {path}: train the shadows first"
        if os.path.exists(path) and cache:
            d = np.load(path)
            assert np.array_equal(d["pool"], pool) and np.array_equal(d["in_mask"], mask_all[s]) \
                and np.array_equal(d["dirty"], dirty), \
                f"{path} was built on a different pool / split"
            phis.append(d["phi"]), masks.append(d["in_mask"])
            continue
        sseed = SHADOW_SEED + s                                # never equal to the target seed
        in_mask = mask_all[s]
        t0 = time.time()
        model = model_from_state(train_stage1(comb, np.r_[dirty, pool[in_mask]], sseed, epochs, lambda *_: None,
                                              lr=lr, batch=batch))
        phi, _ = phi_and_correct(model, comb, pool)
        del model
        torch.cuda.empty_cache()
        if cache:
            np.savez(path + ".tmp.npz", phi=phi, in_mask=in_mask, pool=pool, dirty=dirty)
            os.replace(path + ".tmp.npz", path)
        phis.append(phi), masks.append(in_mask)
        log(f"  [shadow {s + 1}/{k}] trained on {len(dirty) + in_mask.sum()} images ({time.time() - t0:.0f}s)")
    return np.stack(phis), np.stack(masks)


shadows = train_shadows          # original name


# ============================================================
# SCORING A TARGET MODEL
# ============================================================

# from mia_all_homonyms.py:main.evaluate (LiRA part)
def score_target(model, comb, evalset, phis, in_mask, pool, seed):
    """Online / offline LiRA scores and (non-stratified) AUCs of one target model on one forget sense.
    evalset: {"mem": combined idx, "non": combined idx}; phis / in_mask from train_shadows over ``pool``."""
    ppos = {int(i): j for j, i in enumerate(pool)}
    e = evalset
    idx = np.r_[e["mem"], e["non"]]
    phi_e, _ = phi_and_correct(model, comb, idx)
    j = [ppos[int(i)] for i in idx]
    on, off = lira_scores(phi_e, phis[:, j], in_mask[:, j])
    nm = len(e["mem"])
    auc_on, lo, hi = auc_with_ci(on[:nm], on[nm:], np.random.RandomState(seed))
    ci_on = (lo, hi)
    auc_off = auc_with_ci(off[:nm], off[nm:], np.random.RandomState(seed))[0]
    return {"auc_online": float(auc_on), "auc_online_ci": [float(x) for x in ci_on],
            "auc_offline": float(auc_off), "n_mem": int(nm), "n_non": int(len(idx) - nm),
            "s_online_mem": on[:nm].tolist(), "s_online_non": on[nm:].tolist(),
            "s_offline_mem": off[:nm].tolist(), "s_offline_non": off[nm:].tolist()}


# from mia_all_homonyms.py:main.evaluate (accuracies + LiRA)
def evaluate_target(model, lira, phis, in_mask, forget_s, retain_s, homonym, seed):
    """A_f / A_t / A_g on the full test split + LiRA scores for forget sense ``forget_s``."""
    comb = lira["comb"]
    test_cls = comb.targets[lira["test_comb"]]
    _, correct = phi_and_correct(model, comb, lira["test_comb"])
    hom_ids = [comb.class_to_idx[c] for c in lira["senses"] if c.split("_")[0] == homonym]
    acc = split_accuracies(correct, test_cls, comb.class_to_idx[forget_s], comb.class_to_idx[retain_s], hom_ids)
    return {**acc, **score_target(model, comb, lira["evalsets"][forget_s], phis, in_mask, lira["pool"], seed)}


# ============================================================
# SENSE-STRATIFIED AUC AND TABLE
# ============================================================

# from mia_all_homonyms.py:_auc
def _auc(a, b):
    """Mann-Whitney AUC (ties count 1/2)."""
    from scipy.stats import rankdata
    r = rankdata(np.r_[a, b])
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


# from mia_all_homonyms.py:stratified_auc
def stratified_auc(rs, kind, n_boot=N_BOOT_STRATIFIED, seed=0):
    """AUC over within-sense (member, non-member) pairs only, weighted by #pairs per sense,
    with a bootstrap CI that resamples members and non-members within each sense.
    rs: runs of one method (one per forget sense); kind: "offline" | "online". Returns x100 (auc, lo, hi)."""
    mem = [np.asarray(r[f"s_{kind}_mem"]) for r in rs]
    non = [np.asarray(r[f"s_{kind}_non"]) for r in rs]
    w = np.array([len(m) * len(n) for m, n in zip(mem, non)], float)
    val = lambda M_, N_: float(np.dot([_auc(m, n) for m, n in zip(M_, N_)], w) / w.sum())
    rng = np.random.RandomState(seed)
    boots = [val([rng.choice(m, len(m)) for m in mem], [rng.choice(n, len(n)) for n in non]) for _ in range(n_boot)]
    return 100 * val(mem, non), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


def load_runs(out_dir, pattern="runs*.jsonl"):
    """Merge every runs*.jsonl of out_dir (staged shards); skips a partially written last line."""
    runs = []
    for p in sorted(glob.glob(os.path.join(out_dir, pattern))):
        for line in open(p):
            try:
                runs.append(json.loads(line))
            except ValueError:
                continue
    return runs


def missing_runs(runs, methods, senses):
    """(method, forget sense) pairs without a run (mia_all_homonyms.py --stage table check)."""
    return [(m, c) for m in methods for c in senses if not any(r["method"] == m and r["forget"] == c for r in runs)]


# from mia_all_homonyms.py:write_table (M.DISPLAY -> display argument)
def write_table(runs, senses, out_dir, log, epochs, display=None, seed=0):
    """summary.json + table_mia_all.tex (offline LiRA, sense-stratified AUC, 95% bootstrap CI)."""
    display = display or METHOD_DISPLAY
    rows = {}
    for m in TABLE_ORDER:
        rs = [r for r in runs if r["method"] == m]
        if not rs:
            continue
        off, lo, hi = stratified_auc(rs, "offline")
        on, _, _ = stratified_auc(rs, "online")
        per = [100 * r["auc_offline"] for r in rs]
        rows[m] = {"n_senses": len(rs), "A_f": np.mean([r["A_f"] for r in rs]), "A_t": np.mean([r["A_t"] for r in rs]),
                   "A_g": np.mean([r["A_g"] for r in rs]), "auc_offline": off, "ci": [lo, hi],
                   "auc_online": on, "auc_offline_mean": float(np.mean(per)),
                   "auc_offline_std": float(np.std(per)), "dev50": float(np.mean([abs(p - 50) for p in per]))}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2, default=float)

    log("\n" + "=" * 118)
    log(f"LiRA MIA over all homonyms ({len(senses)} forget senses, seed {seed}, Stage-1 {epochs} epochs) | x100, 50 = random")
    log("primary = offline LiRA, sense-stratified AUC (only within-sense member/non-member pairs), 95% bootstrap CI;")
    log("online = online LiRA (secondary: sensitive to unlearning-induced shifts); per-sense = mean+-std of per-sense AUCs")
    log("=" * 118)
    log(f"{'Method':<30}{'senses':>7}{'A_f':>7}{'A_t':>7}{'A_g':>7}{'MIA-AUC':>9}{'95% CI':>15}{'online':>8}"
        f"{'per-sense':>16}{'|AUC-50|':>10}")
    for m, r in rows.items():
        log(f"{display[m]:<30}{r['n_senses']:>4}/{len(senses):<2}{r['A_f']:>7.3f}{r['A_t']:>7.3f}{r['A_g']:>7.3f}"
            f"{r['auc_offline']:>9.2f}{'[%.1f, %.1f]' % tuple(r['ci']):>15}{r['auc_online']:>8.2f}"
            f"{r['auc_offline_mean']:>9.2f}+-{r['auc_offline_std']:<5.2f}{r['dev50']:>10.2f}")
    if "original" in rows and rows["original"]["ci"][0] <= 52:
        log("\n[WARNING] Weak attack: the Original model's AUC CI reaches <= 52. '~50 after unlearning' "
            "is then weak evidence of forgetting; report the Original row next to the others.")

    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Membership inference (offline LiRA~\\cite{carlini2022membership}, shared shadow models) over all "
           + str(len(senses)) + " forget senses of NewHomonym100. MIA-AUC ($\\times 100$) over within-sense "
           "member/non-member pairs, with 95\\% bootstrap CI; 50 = random guessing. Original, Retrain and shadow models use "
           + str(epochs) + "-epoch Stage-1 training" + (" so that the attack has signal" if epochs > 1 else
           " (the main-paper setting)") + "; unlearning hyper-parameters are unchanged "
           "(single seed).}",
           "\\label{tab:mia_all}", "\\begin{tabular}{lcccc}", "\\toprule",
           "Method & $\\mathcal{A}_f\\downarrow$ & $\\mathcal{A}_t\\uparrow$ & $\\mathcal{A}_g\\uparrow$ & "
           "MIA-AUC ($\\rightarrow 50$) \\\\", "\\midrule"]
    for m, r in rows.items():
        name = {"original": "Original (before unlearning)", "retrain": "Retrain (reference)"}.get(m, display[m])
        tex.append(f"{name} & {100 * r['A_f']:.1f} & {100 * r['A_t']:.1f} & {100 * r['A_g']:.1f} & "
                   f"{r['auc_offline']:.1f} {{\\scriptsize[{r['ci'][0]:.1f}, {r['ci'][1]:.1f}]}} \\\\")
        if m == "retrain" or (m == "original" and "retrain" not in rows):
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(os.path.join(out_dir, "table_mia_all.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    return rows

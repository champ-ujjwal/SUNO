"""
Learned (shadow-free) membership-inference attack on 'apple' (mia_evaluation.py; tab:mia_apple / tab:mia_compact).

Members = clean forget-sense training images, non-members = clean forget-sense test images
(evaluation.dedup.build_clean_pools with the apple exemplar folders). Attacks:
    * loss threshold (Yeom et al.)          score = -CE(coarse logits, y)
    * modified-entropy threshold (Song & Mittal)
    * learned attack: StandardScaler + LogisticRegression(C=1, max_iter=5000) on the 7 features of
      evaluation.features.attack_features (CE and Mentr log-scaled), trained on retain-train (members,
      class-balanced subsample) vs retain-test (non-members), applied to D_f^train vs D_f^test.
MIA-AUC with 1000-resample bootstrap CI, MIA-Efficacy, best balanced accuracy, TPR@5%FPR.
Compact table: MIA-AUC x100 averaged over both forget directions per seed, then mean over seeds
(EACL/mia/summarize_mia.py).
"""

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import APPLE_DIRECTIONS, APPLE_HOMONYM, METHOD_DISPLAY
from .features import attack_features, auc_with_ci, best_balanced_acc, tpr_at_fpr


# from mia_evaluation.py:run_attacks
def run_attacks(F_tr, F_te, mem_f, non_f, mem_r, non_r, seed):
    """F_tr/F_te: features of train/test pools. *_f: forget pools, *_r: retain pools (indices into F)."""
    rng = np.random.RandomState(seed)
    res = {}

    # threshold attacks on the forget set
    for name, col in (("loss", 0), ("m_entropy", 4)):
        s_in, s_out = -F_tr[mem_f, col], -F_te[non_f, col]
        auc, lo, hi = auc_with_ci(s_in, s_out, rng)
        res[f"auc_{name}"], res[f"auc_{name}_ci"] = auc, [lo, hi]
        res[f"bacc_{name}"] = best_balanced_acc(s_in, s_out)
        res[f"tpr@5fpr_{name}"] = tpr_at_fpr(s_in, s_out)

    # learned attack: train on retain-train vs retain-test (balanced), test on forget
    def tf(Fm):   # log-scale the heavy-tailed CE / Mentr columns (span ~1e-17 .. 1e2)
        Fm = Fm.copy()
        Fm[:, [0, 4]] = np.log(np.maximum(Fm[:, [0, 4]], 1e-300))
        return Fm
    F_tr, F_te = tf(F_tr), tf(F_te)
    mem_r_bal = rng.choice(mem_r, size=min(len(mem_r), len(non_r)), replace=False)
    X = np.r_[F_tr[mem_r_bal], F_te[non_r]]
    y = np.r_[np.ones(len(mem_r_bal)), np.zeros(len(non_r))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
    cv_p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                             method="predict_proba")[:, 1]
    res["attacker_strength_retain_auc"] = float(roc_auc_score(y, cv_p))
    clf.fit(X, y)
    p_in = clf.predict_proba(F_tr[mem_f])[:, 1]
    p_out = clf.predict_proba(F_te[non_f])[:, 1]
    auc, lo, hi = auc_with_ci(p_in, p_out, rng)
    res["mia_auc"], res["mia_auc_ci"] = auc, [lo, hi]
    res["mia_bacc"] = best_balanced_acc(p_in, p_out)
    res["mia_tpr@5fpr"] = tpr_at_fpr(p_in, p_out)
    res["mia_efficacy"] = float((p_in < 0.5).mean())          # Jia et al.: higher = more forgotten
    res["mia_member_rate_forget_test"] = float((p_out >= 0.5).mean())
    res["_roc"] = {"p_in": p_in.tolist(), "p_out": p_out.tolist()}
    res["n_members"], res["n_nonmembers"] = int(len(mem_f)), int(len(non_f))
    res["n_attack_train"] = int(len(X))
    return res


# from mia_evaluation.py:make_pools (DIRECTIONS -> argument)
def make_pools(train_ds, test_ds, train_sub, test_sub, train_ok, test_ok, directions=None):
    """Positions (into train_sub / test_sub) of members & non-members per direction."""
    directions = directions or APPLE_DIRECTIONS
    tr_cls, te_cls = train_ds.targets[train_sub], test_ds.targets[test_sub]
    pools = {}
    for d, (forget_s, _) in directions.items():
        f_tr, f_te = train_ds.class_to_idx[forget_s], test_ds.class_to_idx[forget_s]
        pools[d] = {
            "mem_f": np.where((tr_cls == f_tr) & train_ok)[0],
            "non_f": np.where((te_cls == f_te) & test_ok)[0],
            "mem_r": np.where((tr_cls != f_tr) & train_ok)[0],
            "non_r": np.where((te_cls != f_te) & test_ok)[0],
        }
    return pools


# from mia_evaluation.py:evaluate_model (DIRECTIONS / HOMONYM -> arguments)
def evaluate_model(model, train_ds, test_ds, train_sub, test_sub, pools, direction, seed, directions=None,
                   homonym=APPLE_HOMONYM):
    directions = directions or APPLE_DIRECTIONS
    forget_s, retain_s = directions[direction]
    F_tr, _ = attack_features(model, train_ds, train_sub)
    F_te, corr_te = attack_features(model, test_ds, test_sub)

    cls_te = test_ds.targets[test_sub]
    f_id, r_id = test_ds.class_to_idx[forget_s], test_ds.class_to_idx[retain_s]
    homonym_ids = [test_ds.class_to_idx[c] for c in test_ds.classes if c.split("_")[0] == homonym]
    acc = {
        "A_f": float(corr_te[cls_te == f_id].mean()),
        "A_t": float(corr_te[cls_te == r_id].mean()),
        "A_g": float(corr_te[~np.isin(cls_te, homonym_ids)].mean()),
    }
    p = pools[direction]
    res = run_attacks(F_tr, F_te, p["mem_f"], p["non_f"], p["mem_r"], p["non_r"], seed)
    return {**acc, **res}


# ============================================================
# REPORTING
# ============================================================

# from mia_evaluation.py:mean_std
def mean_std(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs))) if xs else (float("nan"), float("nan"))


# from mia_evaluation.py:summarize (DIRECTIONS / HOMONYM / DISPLAY -> arguments)
def summarize(runs, methods, seeds, out_dir, log, directions=None, homonym=APPLE_HOMONYM, display=None):
    directions = directions or APPLE_DIRECTIONS
    display = display or METHOD_DISPLAY
    runs = [r for r in runs if r["seed"] in seeds]          # only the requested seeds
    keys = ["A_f", "A_t", "A_g", "auc_loss", "auc_m_entropy", "bacc_loss", "mia_auc", "mia_bacc",
            "mia_tpr@5fpr", "mia_efficacy", "attacker_strength_retain_auc"]
    table = {}
    for d in directions:
        retrain = {k: mean_std([r[k] for r in runs if r["method"] == "retrain" and r["direction"] == d])[0]
                   for k in keys}
        for m in methods:
            rs = [r for r in runs if r["method"] == m and r["direction"] == d]
            if not rs:
                continue
            row = {k: mean_std([r[k] for r in rs]) for k in keys}
            # SalUn-style average gap to Retrain on (A_f, A_t, A_g, MIA-Efficacy)
            gaps = [abs(row[k][0] - retrain[k]) for k in ("A_f", "A_t", "A_g", "mia_efficacy")]
            row["avg_gap_to_retrain"] = (float(np.mean(gaps)), 0.0) if not np.isnan(retrain["A_f"]) else (float("nan"), 0.0)
            row["n"] = len(rs)
            table[(m, d)] = row

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({f"{m}|{d}": v for (m, d), v in table.items()}, f, indent=2)

    for d, (fs, rs_) in directions.items():
        if not any(dd == d for _, dd in table):
            continue
        log("\n" + "=" * 132)
        log(f"MIA on '{homonym}'  |  forget = {fs}, target-retain = {rs_}  |  seeds = {seeds}  "
            f"(mean over seeds; AUC 0.5 = random guessing)")
        log("=" * 132)
        log(f"{'Method':<30}{'A_f':>7}{'A_t':>7}{'A_g':>7}{'AUC-loss':>10}{'AUC-Mentr':>10}"
            f"{'MIA-AUC':>9}{'MIA-BAcc':>9}{'TPR@5%':>8}{'MIA-Eff':>9}{'Gap':>7}{'Atk-str':>9}")
        log("-" * 132)
        for m in methods:
            if (m, d) not in table:
                continue
            r = table[(m, d)]
            log(f"{display[m]:<30}{r['A_f'][0]:>7.3f}{r['A_t'][0]:>7.3f}{r['A_g'][0]:>7.3f}"
                f"{r['auc_loss'][0]:>10.3f}{r['auc_m_entropy'][0]:>10.3f}{r['mia_auc'][0]:>9.3f}"
                f"{r['mia_bacc'][0]:>9.3f}{r['mia_tpr@5fpr'][0]:>8.3f}{r['mia_efficacy'][0]:>9.3f}"
                f"{r['avg_gap_to_retrain'][0]:>7.3f}{r['attacker_strength_retain_auc'][0]:>9.3f}")

    # LaTeX: one block per direction
    pm = max((v["n"] for v in table.values()), default=1) > 1
    dirs = [d for d in directions if any(dd == d for _, dd in table)]
    f2 = lambda v, d=3: f"{v[0]:.{d}f}" + (f"\\scriptsize{{$\\pm${v[1]:.{d}f}}}" if pm else "")
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Membership inference on \\textit{" + homonym + "}. Members are forget-sense training "
           "images, non-members are unseen forget-sense test images (exact and near duplicates removed). "
           "MIA-AUC: learned attack (0.5 = random guessing). MIA-Eff.: fraction of forgotten training samples "
           "predicted as non-members. Gap: mean absolute difference to Retrain over "
           "$\\mathcal{A}_f,\\mathcal{A}_t,\\mathcal{A}_g$, MIA-Eff." + (f" Mean$\\pm$std over {len(seeds)} seeds." if pm else "") + "}",
           "\\label{tab:mia_" + homonym + "}", "\\resizebox{\\linewidth}{!}{",
           "\\begin{tabular}{l" + "cccccc" * len(dirs) + "}", "\\toprule"]
    tex.append(" & " + " & ".join(f"\\multicolumn{{6}}{{c}}{{Forget \\textit{{{fs.replace('_', '--')}}}}}"
                                  for fs, _ in (directions[d] for d in dirs)) + " \\\\")
    tex.append("Method" + (" & $\\mathcal{A}_f\\downarrow$ & $\\mathcal{A}_t\\uparrow$ & $\\mathcal{A}_g\\uparrow$ "
                           "& MIA-AUC$\\rightarrow$0.5 & MIA-Eff. & Gap$\\downarrow$") * len(dirs) + " \\\\")
    tex.append("\\midrule")
    for m in methods:
        cells = []
        for d in dirs:
            r = table.get((m, d))
            if r is None:
                cells += ["--"] * 6
            else:
                cells += [f2(r["A_f"]), f2(r["A_t"]), f2(r["A_g"]), f2(r["mia_auc"]), f2(r["mia_efficacy"]),
                          "--" if m == "retrain" else f"{r['avg_gap_to_retrain'][0]:.3f}"]
        tex.append(f"{display[m]} & " + " & ".join(cells) + " \\\\")
        if m in ("retrain",):
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(os.path.join(out_dir, "table_mia.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    log(f"\nSaved {out_dir}/summary.json and {out_dir}/table_mia.tex")
    return table


# from EACL/mia/summarize_mia.py (compact table, paper tab:mia_compact)
def compact_table(runs, methods, seeds, out_dir, log, display=None):
    """MIA-AUC x100 averaged over the two forget directions per seed, then mean (std) over seeds."""
    display = display or METHOD_DISPLAY
    rows = []
    for m in methods:
        per_seed = [np.mean([r["mia_auc"] for r in runs if r["method"] == m and r["seed"] == s])
                    for s in seeds if any(r["method"] == m and r["seed"] == s for r in runs)]
        rows.append((m, 100 * float(np.mean(per_seed)), 100 * float(np.std(per_seed)), len(per_seed)))
    md = ["| Method | MIA-AUC ×100 (→ 50) | std over seeds | seeds |", "|---|---|---|---|"]
    md += [f"| {display[m]} | {v:.2f} | {s:.2f} | {n} |" for m, v, s, n in rows]
    tex = [r"\begin{tabular}{l|c}", r"\toprule", r"Method & MIA-AUC ($\rightarrow 50$) \\", r"\midrule"]
    for m, v, s, n in rows:
        if m in ("original", "retrain"):
            continue
        if m == "suno_p":
            tex.append(r"\midrule")
        tex.append(f"{display[m]} & {v:.2f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_mia_compact.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "table_mia_compact.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    log("\nCompact (MIA-AUC x100, mean over both forget directions, then over seeds):\n" + "\n".join(md))
    return rows


# from mia_evaluation.py:plot_roc (DIRECTIONS / DISPLAY -> arguments; matplotlib imported lazily)
def plot_roc(runs, direction, seed, out_dir, directions=None, display=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directions = directions or APPLE_DIRECTIONS
    display = display or METHOD_DISPLAY
    plt.figure(figsize=(5, 5))
    for r in runs:
        if r["direction"] != direction or r["seed"] != seed:
            continue
        p_in, p_out = np.array(r["_roc"]["p_in"]), np.array(r["_roc"]["p_out"])
        y = np.r_[np.ones(len(p_in)), np.zeros(len(p_out))]
        fpr, tpr, _ = roc_curve(y, np.r_[p_in, p_out])
        plt.plot(fpr, tpr, label=f"{display[r['method']].split(' (')[0]} ({r['mia_auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random (0.50)")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"MIA ROC: forget {directions[direction][0]}")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"roc_{direction}_seed{seed}.pdf"))
    plt.close()

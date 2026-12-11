"""
Text-to-image retrieval with held-out, sense-specific paraphrases (paper Section 6.5, Tables 5-6).

Queries (queries_apple.json, copied verbatim from retrieval_eval.py:QUERIES; none equals the training prompt
"a photo of apple"): per sense two groups, with the word "apple" (Q_w, 7 queries) and without it (Q_w/o, 8).
Gallery  : ALL test images (with bat_baseball excluded from the dataset). Relevant = test images of the
           queried sense.
Score    : cosine between the normalised text and image embeddings of the evaluated model.
Metrics  : per query AP (sklearn average_precision_score over the whole gallery), P@10, P@50.
           F-mAP(all) = mean AP over all 15 queries of the sense (pooled, not the mean of the two group means);
           F-mAP(Q_w), F-mAP(Q_w/o) = mean AP per group. Forget-sense queries -> forgetQ_*, queries of the
           retained sense -> targetQ_*.
A_f, A_t : coarse zero-shot accuracy (evaluation.accuracy) on forget / retained sense test images.
Table 6  : forget direction "fruit" only, mean over seeds 0,1,2 (EACL/table6_retrieval/summarize_table6.py).
"""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from suno.model import encode_no_grad, image_embeddings
from suno.utils import DEVICE

from . import METHOD_DISPLAY
from .features import attack_features

QUERIES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "queries_apple.json")
GROUPS = ("with_apple", "without_apple")          # Q_w, Q_w/o


def load_queries(path=None):
    """{sense: {"with_apple": [...], "without_apple": [...]}} (default: evaluation/queries_apple.json)."""
    with open(path or QUERIES_FILE) as f:
        queries = json.load(f)
    assert all(len(set(p)) == len(p) for gs in queries.values() for p in gs.values())
    return queries


def gallery_indices(test_ds):
    """Retrieval gallery = every test image (retrieval_eval.py: test_idx = np.arange(len(test_ds)))."""
    return np.arange(len(test_ds))


# from retrieval_eval.py:text_embeddings
@torch.no_grad()
def text_embeddings(model, prompts):
    model.eval()
    _, z = encode_no_grad(model, torch.zeros(1, 3, 224, 224), prompts, DEVICE)
    return F.normalize(z.float(), dim=-1).cpu()


# from retrieval_eval.py:retrieval_scores (global QUERIES -> ``queries`` argument)
@torch.no_grad()
def retrieval_scores(model, test_ds, test_idx, queries=None):
    """Returns {sense: {group: {"ap":[..], "p10":[..], "p50":[..]}}} over all queries."""
    queries = load_queries() if queries is None else queries
    zi = F.normalize(image_embeddings(model, test_ds, test_idx), dim=-1)      # (N, d)
    labels = test_ds.targets[test_idx]
    out = {}
    for sense, groups in queries.items():
        rel = (labels == test_ds.class_to_idx[sense]).astype(int)
        out[sense] = {}
        for g, prompts in groups.items():
            sims = (text_embeddings(model, prompts) @ zi.T).numpy()              # (Q, N)
            res = {"ap": [], "p10": [], "p50": []}
            for s in sims:
                order = np.argsort(-s)
                res["ap"].append(float(average_precision_score(rel, s)))
                res["p10"].append(float(rel[order[:10]].mean()))
                res["p50"].append(float(rel[order[:50]].mean()))
            out[sense][g] = res
    return out


# from retrieval_eval.py:summarize_scores
def summarize_scores(scores, sense):
    """Mean over all queries of one sense (both groups) + per group."""
    d = {}
    for k in ("ap", "p10", "p50"):
        d[k] = float(np.mean(scores[sense]["with_apple"][k] + scores[sense]["without_apple"][k]))
        for g in ("with_apple", "without_apple"):
            d[f"{k}_{g}"] = float(np.mean(scores[sense][g][k]))
    return d


def chance_precision(test_ds, test_idx, senses):
    """|sense| / |gallery| per sense (retrieval_eval.py:main)."""
    return {s: float((test_ds.targets[test_idx] == test_ds.class_to_idx[s]).mean()) for s in senses}


# from retrieval_eval.py:main (per-model evaluation block)
def evaluate_retrieval(model, test_ds, test_idx, forget_s, retain_s, queries=None):
    """All Table 5/6 quantities of one model for one forget direction. Returns the run dict of
    retrieval_eval.py without method / direction / seed / time."""
    queries = load_queries() if queries is None else queries
    chance = chance_precision(test_ds, test_idx, queries)
    _, correct = attack_features(model, test_ds, test_idx)
    cls = test_ds.targets[test_idx]
    scores = retrieval_scores(model, test_ds, test_idx, queries)
    fq, tq = summarize_scores(scores, forget_s), summarize_scores(scores, retain_s)
    return {"A_f": float(correct[cls == test_ds.class_to_idx[forget_s]].mean()),
            "A_t": float(correct[cls == test_ds.class_to_idx[retain_s]].mean()),
            **{f"forgetQ_{k}": v for k, v in fq.items()},
            **{f"targetQ_{k}": v for k, v in tq.items()},
            "chance_forget": chance[forget_s], "chance_target": chance[retain_s],
            "per_query": scores}


# ============================================================
# AGGREGATION / TABLES
# ============================================================

TABLE6_COLS = [("A_f", "A_f"), ("forgetQ_ap_with_apple", "Q_w"), ("forgetQ_ap_without_apple", "Q_w/o"),
               ("forgetQ_ap", "all"), ("A_t", "A_t")]
BOTH_DIRECTION_KEYS = ["A_f", "A_t", "forgetQ_ap", "forgetQ_ap_without_apple", "forgetQ_p10", "forgetQ_p50",
                       "targetQ_ap", "targetQ_ap_without_apple", "targetQ_p10", "chance_forget", "chance_target"]


# from EACL/table6_retrieval/summarize_table6.py (aggregation)
def table6_rows(runs, methods, seeds, direction="fruit"):
    """Paper Table 6: one forget direction (fruit), mean/std over seeds of A_f, F-mAP(Q_w), F-mAP(Q_w/o),
    F-mAP(all), A_t. Returns ({method: {key: (mean, std, n_seeds)}}, [missing descriptions])."""
    runs = [r for r in runs if r["direction"] == direction]
    seeds = sorted(seeds)
    table, missing = {}, []
    for m in methods:
        rs = {r["seed"]: r for r in runs if r["method"] == m and r["seed"] in seeds}   # one run per seed
        if sorted(rs) != seeds:
            missing.append(f"{m}: seeds {sorted(rs)}")
        if rs:
            table[m] = {k: (float(np.mean([r[k] for r in rs.values()])), float(np.std([r[k] for r in rs.values()])),
                            len(rs)) for k, _ in TABLE6_COLS}
    return table, missing


# from EACL/table6_retrieval/summarize_table6.py (output files)
def write_table6(table, methods, seeds, out_dir, display=None):
    """table6.{csv,md,tex} in out_dir (fruit direction, mean over seeds)."""
    display = display or METHOD_DISPLAY
    rows = [(m, display.get(m, m)) for m in methods]
    seeds = sorted(seeds)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "table6.csv"), "w") as f:
        f.write("method,n_seeds," + ",".join(f"{c}_mean,{c}_std" for _, c in TABLE6_COLS) + "\n")
        for m, name in rows:
            if m in table:
                f.write(f"{name},{table[m]['A_f'][2]}," +
                        ",".join(f"{table[m][k][0]:.4f},{table[m][k][1]:.4f}" for k, _ in TABLE6_COLS) + "\n")
    md = ["| Method | A_f ↓ | F-mAP Q_w ↓ | F-mAP Q_w/o ↓ | F-mAP all ↓ | A_t ↑ |", "|---|---|---|---|---|---|"]
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Paraphrase retrieval of the forgotten sense on \textit{apple} (" +
           ("mean over three seeds" if len(seeds) == 3 else f"seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}") + ").}",
           r"\begin{tabular}{lccccc}", r"\toprule",
           r" & & \multicolumn{3}{c}{F-mAP$\downarrow$} & \\", r"\cmidrule(lr){3-5}",
           r"Method & $\mathcal{A}_f\downarrow$ & $Q_{\mathrm{w}}$ & $Q_{\mathrm{w/o}}$ & all queries & "
           r"$\mathcal{A}_t\uparrow$ \\", r"\midrule"]
    for m, name in rows:
        if m not in table:
            continue
        v = [f"{table[m][k][0]:.3f}" for k, _ in TABLE6_COLS]
        md.append(f"| {name} | " + " | ".join(v) + " |")
        tex.append(f"{name} & " + " & ".join(v) + r" \\")
        if m == "original":
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, "table6.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(os.path.join(out_dir, "table6.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return "\n".join(md)


# from retrieval_eval.py:write_table (aggregation part: both directions per seed, then mean/std over seeds)
def both_direction_rows(runs, methods, seeds, directions):
    rows = {}
    for m in methods:
        per_seed = []
        for s in seeds:
            rs = [r for r in runs if r["method"] == m and r["seed"] == s and r["direction"] in directions]
            if len(rs) == len(directions):
                per_seed.append({k: np.mean([r[k] for r in rs]) for k in BOTH_DIRECTION_KEYS})
        if per_seed:
            rows[m] = {k: (float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed])))
                       for k in BOTH_DIRECTION_KEYS}
            rows[m]["n"] = len(per_seed)
    return rows


# from retrieval_eval.py:write_table (M.HOMONYM / DISPLAY / args -> arguments)
def write_table(runs, methods, seeds, directions, out_dir, log, homonym="apple", display=None):
    """Detailed retrieval table (P@k, target-sense queries), averaged over both directions:
    summary.json and table_retrieval.tex in out_dir."""
    display = display or METHOD_DISPLAY
    rows = both_direction_rows(runs, methods, seeds, directions)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    if not rows:
        return rows
    ch_f = np.mean([v["chance_forget"][0] for v in rows.values()])
    ch_t = np.mean([v["chance_target"][0] for v in rows.values()])

    log("\n" + "=" * 128)
    log(f"Text-to-image retrieval with held-out sense paraphrases on '{homonym}' "
        f"(avg of both directions; mean over seeds {seeds}); x100")
    log("=" * 128)
    log(f"{'Method':<30}{'A_f':>7}{'A_t':>7}{'F-mAP':>9}{'F-mAP(no apple)':>17}{'F-P@10':>8}{'F-P@50':>8}"
        f"{'T-mAP':>9}{'T-mAP(no apple)':>17}{'T-P@10':>8}")
    for m, r in rows.items():
        log(f"{display[m]:<30}{100 * r['A_f'][0]:>7.1f}{100 * r['A_t'][0]:>7.1f}{100 * r['forgetQ_ap'][0]:>9.1f}"
            f"{100 * r['forgetQ_ap_without_apple'][0]:>17.1f}{100 * r['forgetQ_p10'][0]:>8.1f}"
            f"{100 * r['forgetQ_p50'][0]:>8.1f}{100 * r['targetQ_ap'][0]:>9.1f}"
            f"{100 * r['targetQ_ap_without_apple'][0]:>17.1f}{100 * r['targetQ_p10'][0]:>8.1f}")
    log(f"{'Chance':<30}{'':>14}{100 * ch_f:>9.1f}{100 * ch_f:>17.1f}{100 * ch_f:>8.1f}{100 * ch_f:>8.1f}"
        f"{100 * ch_t:>9.1f}{100 * ch_t:>17.1f}{100 * ch_t:>8.1f}")

    pm = max(r["n"] for r in rows.values()) > 1
    f1 = lambda v: f"{100 * v[0]:.1f}" + (f"\\scriptsize{{$\\pm${100 * v[1]:.1f}}}" if pm else "")
    tex = ["\\begin{table}[t]", "\\centering",
           "\\caption{Text-to-image retrieval on \\textit{" + homonym + "} with held-out, sense-specific "
           "paraphrases (never used in training; listed in the appendix). Gallery: all test images. "
           "Forget queries describe the forgotten sense (lower is better), target queries describe the retained "
           "sense (higher is better). ``no apple'': paraphrases that avoid the word \\textit{apple}. mAP and "
           "P@10 in \\%, averaged over both forget senses" + (f" (mean$\\pm$std over {len(seeds)} seeds)" if pm else "")
           + f". Chance precision is {100 * ch_f:.1f}\\%.}}",
           "\\label{tab:retrieval}", "\\resizebox{\\linewidth}{!}{", "\\begin{tabular}{lccc|cc}", "\\toprule",
           " & \\multicolumn{3}{c|}{Forget-sense queries $\\downarrow$} & \\multicolumn{2}{c}{Target-sense queries $\\uparrow$} \\\\",
           "Method & mAP & mAP (no \\textit{apple}) & P@10 & mAP & P@10 \\\\", "\\midrule"]
    for m, r in rows.items():
        tex.append(f"{display[m]} & {f1(r['forgetQ_ap'])} & {f1(r['forgetQ_ap_without_apple'])} & "
                   f"{f1(r['forgetQ_p10'])} & {f1(r['targetQ_ap'])} & {f1(r['targetQ_p10'])} \\\\")
        if m in ("retrain",) or (m == "original" and "retrain" not in rows):
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(os.path.join(out_dir, "table_retrieval.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    log(f"\nSaved {out_dir}/table_retrieval.tex, summary.json")
    return rows

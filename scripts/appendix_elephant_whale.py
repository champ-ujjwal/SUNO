#!/usr/bin/env python
"""
Paper Appendix C.1, Table C2: two-sense synthetic homonym 'ElephantAndWhale' on CIFAR-100.

elephant and whale share the text label "ElephantAndWhale" (99-way zero-shot); the other 98 classes are global
retain. Stage 1 = App. C.1 L_merge = L_CLIP + lambda_m * L_ref for one epoch (lambda_m = 40).
Both forget directions: SUNO (sense discovery on all ElephantAndWhale training
images, M = 5 random training images of the forget class as exemplars), SUNO-P and the baselines.

tableC2.tex follows the paper layout (rows whale / elephant / Acc (98 classes); columns pre-trained CLIP, fine-tuned
Stage-1 model, SUNO forget whale, SUNO forget elephant). tableC2_all_methods.tex has every method and direction.

    python scripts/appendix_elephant_whale.py
    python scripts/appendix_elephant_whale.py --smoke
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_reference as P  # noqa: E402
import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402

ROWS = ["pretrained", "original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]


def post(cfg, runs, summary, per_dir, out_dir, log):
    pm = len(cfg["seeds"]) > 1
    directions = list(dict.fromkeys(r["forget"] for r in runs))
    senses = list(dict.fromkeys(directions + [s for r in runs for s in r.get("retain", [])]))
    row_keys = [(s, f"A[{s}]") for s in senses] + [("A_g", "A_g")]

    def cell(m, d, k):
        return per_dir.get(m, {}).get(d, {}).get(k)

    # paper layout (SUNO): pre-trained and Stage-1 do not depend on the direction -> first direction's value
    d0 = directions[0]
    cols = [("Pre-trained CLIP", "pretrained", d0), ("Fine-tuned (Stage 1)", "original", d0)]
    cols += [(f"Forget {d.capitalize()}", "suno", d) for d in directions]
    c2 = {k_name: {c[0]: cell(c[1], c[2], key) for c in cols} for k_name, key in row_keys}
    rows = [[E.tex_escape(n.capitalize()) if n != "A_g" else r"Acc (global)"]
            + [E.fmt(c2[n][c[0]], digits=2, pm=pm) for c in cols] for n, _ in row_keys]
    E.latex_table(os.path.join(out_dir, "tableC2.tex"),
                  "Selective homonym-specific unlearning in the synthetic \\textit{ElephantAndWhale} setup (SUNO).",
                  "tab:elephant_whale", ["ElephantAndWhale"] + [c[0] for c in cols], rows)

    # every method, both directions
    keys = [k for _, k in row_keys]
    pre = [" & " + " & ".join(r"\multicolumn{%d}{c}{forget %s}" % (len(keys), d) for d in directions) + r" \\"]
    rows = E.method_rows([m for m in ROWS if m in per_dir],
                         lambda m: [E.DISPLAY[m]] + [E.fmt(cell(m, d, k), digits=2, pm=pm)
                                                     for d in directions for k in keys])
    E.latex_table(os.path.join(out_dir, "tableC2_all_methods.tex"),
                  "ElephantAndWhale: every method and forget direction (per-sense accuracy, global accuracy).",
                  "tab:elephant_whale_all", ["Method"] + [n.capitalize() if n != "A_g" else "Acc"
                                                         for _ in directions for n, _ in row_keys], rows,
                  pre_header=pre)

    paper_cols = ["Pre-trained CLIP", "Fine-tuned (Stage 1)", "Forget Whale", "Forget Elephant"]
    comparison = {}
    for n, ref in P.TABLEC2.items():
        if n in c2:
            comparison[n] = {c: {"reproduced": c2[n][c]["mean"], "paper": p, "diff": c2[n][c]["mean"] - p}
                             for c, p in zip(paper_cols, ref) if c2[n].get(c)}
    log("\nTable C2 (reproduced / paper)")
    for n, d in comparison.items():
        log(f"  {n:<10}" + "".join(f"  {c}: {v['reproduced']:.2f} / {v['paper']:.2f}" for c, v in d.items()))
    return {"tableC2": {n: {c: v for c, v in d.items()} for n, d in c2.items()}, "paper_tableC2": P.TABLEC2,
            "comparison_with_paper": comparison}


if __name__ == "__main__":
    E.main(default_config=default_config_path("appendix_elephant_whale.yaml"), description=__doc__, post=post)

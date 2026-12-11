#!/usr/bin/env python
"""
Paper Table 3 (App. C.2): multi-sense synthetic homonym 'reptile' on CIFAR-100.

crocodile, dinosaur, lizard, snake and turtle share the text label "reptile" (96-way zero-shot over the merged
label + the other 95 classes). Forget sense snake; the four other reptile classes are the target-retain senses; the
other 95 classes are global retain. Stage 1 = App. C.1 merge objective L_CLIP + lambda_m ||z_ft - z_orig||^2
(lambda_m = 40), then SUNO (sense discovery on all reptile training images, M = 5 random snake training images as
exemplars), SUNO-P and the baselines.

Columns: snake (A_f), crocodile, dinosaur, lizard, turtle (per-sense accuracy of the retained senses), Acc (95).

    python scripts/table3_reptile.py
    python scripts/table3_reptile.py --smoke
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
    tables = {}
    for forget in dict.fromkeys(r["forget"] for r in runs):
        task = next(r for r in runs if r["forget"] == forget)
        cols = [forget] + list(task["retain"])
        keys = [f"A[{c}]" for c in cols] + ["A_g"]
        values = {m: {k: per_dir[m][forget].get(k) for k in keys}
                  for m in ROWS if per_dir.get(m, {}).get(forget)}
        rows = E.method_rows(list(values),
                             lambda m: [E.DISPLAY[m]] + [E.fmt(values[m][k], digits=2, pm=pm) for k in keys])
        E.latex_table(os.path.join(out_dir, f"table3_forget_{E.safe_name(forget)}.tex"),
                      "Unlearning on the synthetic CIFAR-100 homonym \\textit{" + E.tex_escape(task["homonym"])
                      + "} with the \\textit{" + E.tex_escape(forget) + "} sense as the forget target. $\\mathcal{A}_f$ "
                      "on " + E.tex_escape(forget) + ", $\\mathcal{A}_t$ on the retained senses, $\\mathcal{A}_g$ on the "
                      "remaining classes.", f"tab:synthetic_{E.safe_name(task['homonym'])}",
                      ["Method"] + [E.tex_escape(c.capitalize()) for c in cols] + ["Acc (global)"], rows,
                      pre_header=[r" & $\mathcal{A}_f\downarrow$ & \multicolumn{%d}{c}{$\mathcal{A}_t\uparrow$} & "
                                  r"$\mathcal{A}_g\uparrow$ \\" % len(task["retain"])])
        tables[forget] = values
    out = {"per_sense": tables}
    if "snake" in tables:
        keys = [f"A[{c}]" for c in P.TABLE3_COLUMNS[:-1]] + ["A_g"]
        comparison = E.compare_with_paper(tables["snake"], P.TABLE3, keys)
        E.log_comparison(log, "Table 3 (forget snake)", comparison, keys)
        out.update(paper_table3=P.TABLE3, comparison_with_paper=comparison)
    return out


if __name__ == "__main__":
    E.main(default_config=default_config_path("table3_reptile.yaml"), description=__doc__, post=post)

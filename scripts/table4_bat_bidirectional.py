#!/usr/bin/env python
"""
Paper Table 4: bidirectional homonym unlearning on bat.

Left: forget bat_animal (target-retain bat_cricket, the paper's "bat sport"); right: forget bat_cricket (target-retain
bat_animal). Global retain = the other 14 homonyms (bat_baseball excluded everywhere). All methods
start from the same Stage-1 model; SUNO uses M = 5 random training images of the forget sense as exemplars
(the RN50 config: the first 5 sorted training images, as resnet_bat_accuracy.py).

    python scripts/table4_bat_bidirectional.py
    python scripts/table4_bat_bidirectional.py --seeds 0 1 2
    python scripts/table4_bat_bidirectional.py --smoke

The ResNet-50 variant (App. D, Table D3) is configs/ablations/backbone/rn50_bat.yaml; it writes tableD3.tex and
compares with the paper's Table D3 (scripts/paper_reference.py:TABLED3) instead of Table 4:
    python scripts/table4_bat_bidirectional.py --config configs/ablations/backbone/rn50_bat.yaml
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_reference as P  # noqa: E402
import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402

ROWS = ["pretrained", "original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]
KEYS = ["A_f", "A_t", "A_g"]
SENSE_NAME = {"bat_animal": "bat animal", "bat_cricket": "bat sport"}


def post(cfg, runs, summary, per_dir, out_dir, log):
    pm = len(cfg["seeds"]) > 1
    rn = str(cfg["model"]["backbone"]).upper().startswith("RN")      # App. D, Table D3 (ResNet-50)
    name, ref_table = ("Table D3", P.TABLED3) if rn else ("Table 4", P.TABLE4)
    directions = [d for d in P.TABLE4_SENSES if any(r["forget"] == d for r in runs)]
    directions += [d for d in dict.fromkeys(r["forget"] for r in runs) if d not in directions]
    rows = E.method_rows([m for m in ROWS if m in per_dir],
                         lambda m: [E.DISPLAY[m]] + [E.fmt(per_dir[m].get(d, {}).get(k), pm=pm)
                                                     for d in directions for k in KEYS])
    pre = [" & " + " & ".join(r"\multicolumn{3}{c}{%s}" % E.tex_escape(SENSE_NAME.get(d, d)) for d in directions)
           + r" \\"]
    if rn:
        tex, label = "tableD3.tex", "tab:bat_rn50"
        caption = ("Bidirectional homonym unlearning with a ResNet-50 visual encoder. Left: bat animal as the forget "
                   "sense; right: bat sport (bat\\_cricket) as the forget sense.")
    else:
        tex, label = "table4.tex", "tab:bat"
        caption = ("Evaluation of unlearning methods on the \\textit{bat} homonym of Homonym18K. Left: bat animal as "
                   "the forget class; right: bat sport (bat\\_cricket) as the forget class.")
    E.latex_table(os.path.join(out_dir, tex), caption, label,
                  ["Method"] + [h for _ in directions for h in (r"$\mathcal{A}_f\downarrow$", r"$\mathcal{A}_t\uparrow$",
                                                                 r"$\mathcal{A}_g\uparrow$")], rows, pre_header=pre)
    comparison = {}
    for i, d in enumerate(P.TABLE4_SENSES):
        vals = {m: per_dir[m][d] for m in per_dir if d in per_dir[m]}
        ref = {m: v[i] for m, v in ref_table.items()}
        comparison[d] = E.compare_with_paper(vals, ref, KEYS)
        E.log_comparison(log, f"{name}, forget {d}", comparison[d], KEYS)
    key = "paper_tableD3" if rn else "paper_table4"
    return {"paper_table": name, key: ref_table, "comparison_with_paper": comparison}


if __name__ == "__main__":
    E.main(default_config=default_config_path("table4_bat.yaml"), description=__doc__, post=post)

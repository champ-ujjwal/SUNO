#!/usr/bin/env python
"""
Paper Table 1: selective homonym unlearning on Homonym18K, averaged over all homonyms.

All 15 homonyms x 2 forget directions (30 tasks); methods GA, GradDiff, KL Minimization, Fisher, EMMN, CLIPErase,
SUNO-P, SUNO (+ the Stage-1 'Original' model as reference row). A_vf / A_vt / A_vg = mean over the 30 tasks
(and over seeds, if several). SUNO exemplars: M = 5 random training images of the forget sense (seeded); the two
apple senses use the hand-picked exemplar folders (configs/main/table1_homonym18k.yaml).

    python scripts/table1_homonym18k.py                       # configs/main/table1_homonym18k.yaml
    python scripts/table1_homonym18k.py --seeds 0 1 2 --output_dir outputs/table1_3seeds
    python scripts/table1_homonym18k.py --smoke --homonyms bat --methods ga suno
    python scripts/table1_homonym18k.py --print_config

Outputs (experiment folder): table1.tex, results.json (summary, per-direction / per-homonym values, comparison with
the paper, runs), runs.jsonl, log.txt, table_summary.tex, table_per_direction.tex.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_reference as P  # noqa: E402
import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402

ROWS = ["original", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]
KEYS = ["A_f", "A_t", "A_g"]


def per_homonym(runs, seeds):
    """{method: {homonym: aggregate over its two directions}}."""
    out = {}
    for m in E.method_order({r["method"] for r in runs}):
        rs = [r for r in runs if r["method"] == m]
        out[m] = {h: E.aggregate([r for r in rs if r["homonym"] == h], seeds)
                  for h in dict.fromkeys(r["homonym"] for r in rs)}
    return out


def post(cfg, runs, summary, per_dir, out_dir, log):
    pm = len(cfg["seeds"]) > 1
    rows = E.method_rows([m for m in ROWS if m in summary],
                         lambda m: [E.DISPLAY[m]] + [E.fmt(summary[m].get(k), pm=pm) for k in KEYS])
    n_tasks = len({(r["homonym"], r["forget"]) for r in runs})
    E.latex_table(os.path.join(out_dir, "table1.tex"),
                  f"Unlearning performance on Homonym18K, averaged across all homonyms ({n_tasks} forget tasks"
                  + (f", mean$\\pm$std over {len(cfg['seeds'])} seeds" if pm else "") + "). For each homonym, one "
                  "sense is forgotten while the other sense (target-retain) and the remaining classes (global-retain) "
                  "are preserved.",
                  "tab:homonym18k",
                  ["Method", r"$\mathcal{A}_{vf}\downarrow$", r"$\mathcal{A}_{vt}\uparrow$",
                   r"$\mathcal{A}_{vg}\uparrow$"], rows)
    comparison = E.compare_with_paper(summary, P.TABLE1, KEYS)
    E.log_comparison(log, "Table 1", comparison, KEYS)
    return {"per_homonym": per_homonym(runs, cfg["seeds"]), "paper_table1": P.TABLE1,
            "comparison_with_paper": comparison}


if __name__ == "__main__":
    E.main(default_config=default_config_path("table1_homonym18k.yaml"), description=__doc__, post=post)

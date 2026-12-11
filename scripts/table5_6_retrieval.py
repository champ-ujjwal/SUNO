#!/usr/bin/env python
"""
Paper Tables 5-6 (Sec. 6.5): does SUNO forget the word or the concept? Paraphrase text-to-image retrieval on apple.

Table 5  the held-out paraphrases of the forgotten sense apple_fruit (evaluation/queries_apple.json): 7 queries with
         the word "apple" (Q_w) and 8 without (Q_w/o); never used in training or unlearning. The apple_company
         paraphrases (reverse direction) are written to table5_queries_apple_company.tex.
Table 6  forget apple_fruit: A_f, F-mAP over Q_w, Q_w/o and all 15 queries (mean AP, sklearn average precision over
         the whole gallery = every test image), A_t; mean over seeds 0, 1, 2 (evaluation/retrieval.py).
Both forget directions are run (retrieval_eval.py); table_retrieval.tex is the detailed table averaged over both
directions (F-mAP, P@10, target-sense queries). SUNO uses the hand-picked apple exemplar folders.

    python scripts/table5_6_retrieval.py                       # seeds 0 1 2, both directions
    python scripts/table5_6_retrieval.py --seeds 0
    python scripts/table5_6_retrieval.py --smoke               # needs $SUNO_EXEMPLAR_ROOT/apple_{fruit,company}

Outputs: table5_queries_<sense>.tex, table6.{tex,md,csv}, table_retrieval.tex, summary.json (both directions),
results.json (incl. comparison with the paper), runs.jsonl (with per-query AP / P@10 / P@50).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_reference as P  # noqa: E402
import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402

ROWS = ["pretrained", "original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]
TABLE6_KEYS = ["A_f", "forgetQ_ap_with_apple", "forgetQ_ap_without_apple", "forgetQ_ap", "A_t"]


def write_table5(queries, out_dir):
    """One LaTeX table per sense: the Q_w and Q_w/o paraphrases (paper Table 5 for apple_fruit)."""
    files = []
    for sense, groups in queries.items():
        w, wo = groups["with_apple"], groups["without_apple"]
        rows = [["; ".join(w), "; ".join(wo)]]
        files.append(E.latex_table(
            os.path.join(out_dir, f"table5_queries_{sense}.tex"),
            "Held-out paraphrases of \\textit{" + E.tex_escape(sense) + "}, unused during fine-tuning and unlearning.",
            f"tab:queries_{sense}",
            [f"With ``apple'', $Q_w$ ({len(w)})", f"Without ``apple'', $Q_{{w/o}}$ ({len(wo)})"], rows,
            colspec="p{0.45\\linewidth}p{0.45\\linewidth}"))
    return files


def post(cfg, runs, summary, per_dir, out_dir, log):
    from evaluation.retrieval import load_queries, table6_rows, write_table, write_table6
    queries = load_queries(cfg["retrieval"].get("queries"))
    write_table5(queries, out_dir)
    seeds = sorted(cfg["seeds"])
    methods = [m for m in ROWS if any(r["method"] == m for r in runs)]
    direction = cfg["retrieval"]["table6_direction"]
    table, missing = table6_rows(runs, methods, seeds, direction=direction)
    if missing:
        log(f"  [table6] incomplete seeds: {missing}")
    md = write_table6(table, [m for m in methods if m in table], seeds, out_dir, display=E.DISPLAY)
    log("\nTable 6 (forget " + direction + ")\n" + md)
    directions = list(dict.fromkeys(r["forget"] for r in runs))
    write_table(runs, methods, seeds, directions, out_dir, log, homonym=runs[0]["homonym"] if runs else "apple",
                display=E.DISPLAY)
    values = {m: {k: {"mean": v[0], "std": v[1]} for k, v in table[m].items()} for m in table}
    comparison = E.compare_with_paper(values, P.TABLE6, TABLE6_KEYS) if direction == "apple_fruit" else {}
    if comparison:
        E.log_comparison(log, "Table 6", comparison, TABLE6_KEYS)
    return {"table6": {m: {k: {"mean": v[0], "std": v[1], "n_seeds": v[2]} for k, v in table[m].items()}
                       for m in table},
            "table6_missing": missing, "queries": queries, "paper_table6": P.TABLE6,
            "comparison_with_paper": comparison}


if __name__ == "__main__":
    E.main(default_config=default_config_path("table5_6_retrieval.yaml"), description=__doc__, post=post)

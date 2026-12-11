#!/usr/bin/env python
"""
Learned membership-inference attack on apple (mia_evaluation.py). Supplementary to the LiRA attack of
paper Sec. 7.8 (Table 12); not a table of the paper.

For every seed (0, 1, 2) and forget direction (apple_fruit, apple_company): Original, Retrain (Stage 1 without the
forget sense), the baselines, CLIPErase, SUNO-P and SUNO are evaluated with
    * A_f / A_t / A_g (coarse zero-shot accuracy on the full test set),
    * threshold attacks (loss, modified entropy) and the learned attack (StandardScaler + LogisticRegression on 7
      features, trained on retain-train members vs retain-test non-members, applied to D_f^train vs D_f^test):
      MIA-AUC with 1000-resample bootstrap CI, MIA-Efficacy, best balanced accuracy, TPR@5%FPR.
Members / non-members are duplicate-free (evaluation/dedup.py), the apple exemplar images are removed.

    python scripts/apple_mia_learned.py                       # seeds 0 1 2, both directions
    python scripts/apple_mia_learned.py --seeds 0
    python scripts/apple_mia_learned.py --smoke               # needs $SUNO_EXEMPLAR_ROOT/apple_{fruit,company}

Outputs (besides the engine files): table_mia.tex and summary.json (mia_evaluation.py:summarize, one block per
direction, mean +- std over seeds), table_mia_compact.{tex,md} (MIA-AUC x100 averaged over both directions per
seed, then over seeds), roc_<forget sense>_seed<first seed>.pdf, dedup_cache.npz.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402


def post(cfg, runs, summary, per_dir, out_dir, log):
    import numpy as np
    from evaluation import ALL_METHODS, METHOD_DISPLAY
    from evaluation.mia_learned import compact_table, plot_roc, summarize
    if not runs:
        return {}
    seeds = list(cfg["seeds"])
    methods = [m for m in ALL_METHODS if any(r["method"] == m for r in runs)]
    directions = {}
    for r in runs:
        directions.setdefault(r["direction"], (r["forget"], r["retain"][0]))
    homonym = runs[0]["homonym"]
    table = summarize(runs, methods, seeds, out_dir, log, directions=directions, homonym=homonym,
                      display=METHOD_DISPLAY)
    rows = compact_table(runs, methods, seeds, out_dir, log, display=METHOD_DISPLAY)
    for d in directions:
        plot_roc(runs, d, seeds[0], out_dir, directions=directions, display=METHOD_DISPLAY)
    # from mia_evaluation.py:main (sanity warning on attack strength)
    orig = [r for r in runs if r["method"] == "original"]
    if orig and np.mean([r["auc_loss"] for r in orig]) < 0.55:
        log("\n[NOTE] Original model's forget-set MIA AUC < 0.55: membership signal before unlearning is weak, "
            "so near-0.5 AUCs after unlearning are only weakly informative. Consider --set stage1.epochs=3 or 5 "
            "for a stronger-memorisation setting (report both).")
    return {"mia_learned": {f"{m}|{d}": v for (m, d), v in table.items()},
            "mia_compact": [{"method": m, "mia_auc_x100": v, "std_over_seeds": s, "n_seeds": n}
                            for m, v, s, n in rows],
            "comparison_with_paper": {},
            "paper_note": "the current paper text has no apple membership-inference table; no paper numbers"}


if __name__ == "__main__":
    E.main(default_config=default_config_path("apple_mia_learned.yaml"), description=__doc__, post=post)

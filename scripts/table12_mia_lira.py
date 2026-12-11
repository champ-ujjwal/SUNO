#!/usr/bin/env python
"""
Membership inference over all 30 forget senses with shared-shadow LiRA (paper Sec. 7.8, Table 12;
mia_all_homonyms.py). Carlini et al., "Membership Inference Attacks From First Principles", S&P 2022.

Setting (evaluation/mia_lira.py, unchanged logic)
    targets   Original (Stage 1 on all 30 senses), Retrain (Stage 1 without the forget sense), GA, GradDiff, KL, Fisher,
              EMMN, CLIPErase, SUNO-P, SUNO; single target seed 0.
    exemplars SUNO uses M = 5 random duplicate-free TEST images of the forget sense (RNG 1234 + seed); they are removed
              from the non-members and from the attacker pool.
    shadows   K = 16 Stage-1 models, each on the target's never-evaluated near-duplicate training images (always IN)
              + a balanced random half of the attacker pool (every image IN for exactly K/2 shadows).
    score     offline LiRA (primary) and online LiRA on phi = log(p_y / (1 - p_y)); sense-stratified AUC with a
              500-resample bootstrap CI (50 = random guessing).

Stage-1 epochs (Original, Retrain and every shadow): stage1.epochs, default 10 = the default of
mia_all_homonyms.py (--stage1_epochs 10), which gives the attack membership signal. The one-epoch Stage 1 of the main
experiments is  --set stage1.epochs=1 . Unlearning hyper-parameters are those
of every other table. The shadow cache files are named shadow<s>_e<epochs>.npz, so both settings can share a folder.

    python scripts/table12_mia_lira.py                                  # everything in one process
    python scripts/table12_mia_lira.py --set stage1.epochs=1 --output_dir outputs/table12_s1e1
    python scripts/table12_mia_lira.py --smoke                          # 2 homonyms, 4 shadows, 1 epoch, tiny data

Staged / multi-GPU use (lira.stage; mia_all_homonyms.py --stage):
    --set lira.stage=prep                                  duplicate removal only (run first, once)
    --set lira.stage=original                              train the Original Stage-1 model only
    --set lira.stage=shadow "lira.shadow_ids=[0,1,2,3]"    train these shadows (one process per GPU)
    --set lira.stage=run lira.tag=part1 --homonyms apple bank   unlearning + scoring; needs every shadow cached;
                                                           results go to runs_<tag>.jsonl
    --set lira.stage=table                                 merge runs*.jsonl and write table_mia_all.tex
Outputs: table_mia_all.tex, summary.json (mia_lira.write_table), results.json, runs*.jsonl, shadows/, dedup_cache.npz.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402


def prepare(cfg):
    cfg["evaluation"]["mode"] = "lira"
    return cfg


def post(cfg, runs, summary, per_dir, out_dir, log):
    note = {"stage1_epochs": cfg["stage1"]["epochs"], "shadows": cfg["lira"]["shadows"],
            "stage1_epochs_note": "default 10 = mia_all_homonyms.py --stage1_epochs default; the paper's main "
                                  "setting is 1 (--set stage1.epochs=1)"}
    if "original" in summary and "auc_offline" in summary["original"]:
        log(f"  Original model offline LiRA AUC (per-sense mean): {summary['original']['auc_offline']['mean']:.3f}")
    return {"lira": note}


if __name__ == "__main__":
    E.main(default_config=default_config_path("table12_mia_lira.yaml"), description=__doc__, post=post,
           prepare=prepare)

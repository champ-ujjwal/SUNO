#!/usr/bin/env python
"""
Paper Table 2: standard class-level unlearning on CIFAR-100.

Forget class 'apple' (configs/main/table2_cifar100.yaml; cifar100_class_unlearning.py); the other 99 classes are
global retain; 100-way zero-shot classification with "a photo of <class>". A_vf = accuracy on the forget-class test
images, A_vg = accuracy on the other classes' test images. The paper caption averages over all 100 forget classes:
run them with  --directions all  (100 x the cost of one run).

SUNO row: without a homonym the forget class has a single sense and SUNO reduces to SUNO-P. The
SUNO row is NOT run; it is reported as the SUNO-P result and flagged (dagger in table2.tex, "derived_from":
"suno_p" in results.json).

    python scripts/table2_cifar100.py
    python scripts/table2_cifar100.py --directions all            # the paper's 100-class average
    python scripts/table2_cifar100.py --smoke                     # 20 train / 5 test images per class

CIFAR-100 is read from $SUNO_CIFAR_ROOT (downloaded by torchvision if missing).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paper_reference as P  # noqa: E402
import run_unlearning as E  # noqa: E402
from experiment_config import default_config_path  # noqa: E402

ROWS = ["pretrained", "original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"]
KEYS = ["A_f", "A_g"]


def prepare(cfg):
    cfg["single_sense"] = True                     # Table 2 is always reported with SUNO == SUNO-P
    return cfg


def post(cfg, runs, summary, per_dir, out_dir, log):
    pm = len(cfg["seeds"]) > 1
    rows = E.method_rows([m for m in ROWS if m in summary],
                         lambda m: [E.DISPLAY[m] + (r"$^\dagger$" if summary[m].get("derived_from") else "")]
                         + [E.fmt(summary[m].get(k), pm=pm) for k in KEYS])
    forget = sorted({r["forget"] for r in runs})
    what = f"forget class {forget[0]}" if len(forget) == 1 else f"averaged over {len(forget)} forget classes"
    E.latex_table(os.path.join(out_dir, "table2.tex"),
                  "Standard class-level unlearning on CIFAR-100 (" + what + "). The remaining classes form the "
                  "global-retain set.", "tab:cifar100",
                  ["Method", r"$\mathcal{A}_{vf}\downarrow$", r"$\mathcal{A}_{vg}\uparrow$"], rows,
                  notes=[r"$^\dagger$ Not run: without a homonym SUNO reduces to SUNO-P; the SUNO-P result is reported."])
    comparison = E.compare_with_paper(summary, P.TABLE2, KEYS)
    protocol = None
    if len(forget) < 100:
        names = ", ".join(forget) if len(forget) <= 5 else ", ".join(forget[:5]) + ", ..."
        protocol = (f"forget class{'es' if len(forget) > 1 else ''} {names} only "
                    f"({len(forget)} of 100); paper = mean over all 100 forget classes (run --directions all)")
        comparison = {"protocol": protocol, **comparison}
        log(f"\n[WARN] Table 2 comparison: {protocol}. The differences below are not like-for-like.")
    E.log_comparison(log, "Table 2", {m: v for m, v in comparison.items() if m != "protocol"}, KEYS)
    log("  [note] SUNO row = SUNO-P result (not run, single_sense). The paper prints SUNO 0.887 / SUNO-P 0.891 A_vg.")
    return {"paper_table2": P.TABLE2, "comparison_with_paper": comparison, "protocol_note": protocol,
            "suno_row": {"run": False, "reported_as": "suno_p", "note": E.SINGLE_SENSE_NOTE}}


if __name__ == "__main__":
    E.main(default_config=default_config_path("table2_cifar100.yaml"), description=__doc__, post=post,
           prepare=prepare)

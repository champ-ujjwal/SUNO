#!/usr/bin/env python
"""
SUNO on a synthetic CIFAR-100 homonym: two (or more) CIFAR-100 classes are merged under one new text label, and
SUNO forgets one of them (one "sense" of the new label) while keeping the other(s) and the remaining classes.

Example (paper App. C.1, Table C2): elephant and whale share the label "ElephantAndWhale" (99-way zero-shot);
forget whale, then forget elephant.

    python scripts/merge_unlearn.py --classes elephant whale                    # label ElephantAndWhale, both directions
    python scripts/merge_unlearn.py --classes apple pear --label fruit --forget pear

Pipeline (per seed)
    data      MergedCifar100: the merged classes are paired with "a photo of <label>", every other class keeps
              "a photo of <class>"; the zero-shot gallery has the label once (99 labels for a two-class merge).
    Stage 1   CLIP ViT-B/32 + LoRA on both encoders, App. C.1 merge objective
              L_merge = L_CLIP + lambda_m * 1/N sum ||z_ft - z||^2   (z: image embeddings of pre-trained CLIP),
              Adam lr 1e-5, batch 32, on the 50,000 training images (default 1 epoch, lambda_m 40).
    SUNO      for every forget class f (a "direction"):
                1. sense discovery: K-Means++ on the Stage-1 image embeddings of all training images of the merged
                   label, K by the elbow rule (K = 1..8); the cluster nearest the prototype of M = 5 random
                   training images of f is the discovered forget set D_f, the rest D_t (purity = share of f in D_f)
                2. unlearning (17 epochs, AdamW lr 5e-5, batch 32, image LoRA only, text encoder frozen):
                   lambda_f (z^T t_label)^2 on D_f + lambda_t ||z - z_bar||^2 on D_t + lambda_g ||z - z_bar||^2 on
                   D_g (the other classes), lambda_f, lambda_t, lambda_g = 1, 5, 3
    Evaluate  zero-shot over the gallery on the CIFAR-100 test set; a prediction is correct iff it is the image's
              (merged) label. Per-class accuracy of every merged class, and Acc = accuracy on the other classes.
    Reference rows: pre-trained CLIP and the Stage-1 model (no unlearning).

Outputs (<out>): runs.jsonl (one line per method / direction / seed), table.md, results.json, log.txt, Stage-1
checkpoint stage1/*.pt (reused when the script is run again with the same recipe).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

METHODS = ["pretrained", "original", "suno"]
DISPLAY = {"pretrained": "Pre-trained CLIP", "original": "Fine-tuned (Stage 1)", "suno": "SUNO"}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", required=True, help="CIFAR-100 classes to merge (e.g. elephant whale)")
    ap.add_argument("--label", default=None, help="new text label (default: ElephantAndWhale-style concatenation)")
    ap.add_argument("--forget", nargs="+", default=None, help="forget classes (default: each merged class in turn)")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--s1_epochs", type=int, default=1, help="Stage-1 epochs (paper: 1)")
    ap.add_argument("--lambda_m", type=float, default=40.0, help="Stage-1 lambda_m (paper: not stated; 40)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/merge/<label>)")
    ap.add_argument("--num_workers", type=int, default=6, help="DataLoader workers")
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing (20 train / 5 test images per class)")
    a = ap.parse_args()
    a.classes = [c.replace("_", " ") for c in a.classes]
    if len(set(a.classes)) < 2:
        ap.error("--classes needs at least two different CIFAR-100 classes")
    a.label = a.label or "And".join(c.title().replace(" ", "") for c in a.classes)
    a.forget = [c.replace("_", " ") for c in a.forget] if a.forget else list(a.classes)
    if not set(a.forget) <= set(a.classes):
        ap.error(f"--forget {a.forget} must be among --classes {a.classes}")
    a.out = a.out or os.path.join(ROOT, "outputs", "merge" + ("_smoke" if a.smoke else ""), a.label)
    return a


# ============================================================
# DATA, STAGE 1, SUNO, EVALUATION
# ============================================================

def load_data(a, cfg):
    from suno.data import MergedCifar100, make_transform
    d = cfg["data"]
    tfm = make_transform(d["image_size"], d["mean"], d["std"])
    merge = {a.label: list(a.classes)}
    tr = MergedCifar100(True, tfm, merge, root=cfg["paths"]["cifar_root"])
    te = MergedCifar100(False, tfm, merge, root=cfg["paths"]["cifar_root"])
    if a.smoke:
        tr_sub = np.concatenate([tr.idx_of(c)[:20] for c in tr.classes])
        te_sub = np.concatenate([te.idx_of(c)[:5] for c in te.classes])
    else:
        tr_sub, te_sub = np.arange(len(tr)), np.arange(len(te))
    return tr, te, tr_sub, te_sub, tfm


def stage1_state(a, tr, tr_sub, seed, log):
    """Stage-1 merge model, cached under <out>/stage1 (file name = recipe)."""
    from suno import config as C
    from suno.stage1 import get_stage1
    name = f"merge_lm{a.lambda_m:g}" + ("_smoke" if a.smoke else "")
    return get_stage1(name, tr, tr_sub, seed, a.s1_epochs, os.path.join(a.out, "stage1"), log,
                      lr=C.STAGE1_LR, batch=C.STAGE1_BATCH, lambda_m=a.lambda_m)


def index_sets(a, tr, tr_sub, forget):
    """D_f (true forget class), D_h (all images of the merged label), D_g (every other class)."""
    f_idx = np.intersect1d(tr.idx_of(forget), tr_sub)
    hom = np.intersect1d(tr.merged_idx(a.label), tr_sub)
    return {"f": f_idx, "hom": hom, "g": np.setdiff1d(tr_sub, hom)}


def run_suno_direction(a, cfg, model, tr, sets, forget, seed, log):
    """Sense discovery + SUNO unlearning in place on ``model``; returns the discovery info."""
    from suno.discovery import suno_discover_forget_set_from_indices
    from suno.unlearn import run_suno
    disc = dict(cfg["discovery"])
    n_ex = disc.pop("num_exemplars")
    rng = np.random.RandomState(seed)                     # M random training images of the forget class
    ex_idx = np.sort(rng.choice(sets["f"], min(n_ex, len(sets["f"])), replace=False))
    df, dt, info = suno_discover_forget_set_from_indices(model, tr, sets["hom"], ex_idx, forget, seed, log, **disc)
    info["exemplars"] = [int(i) for i in ex_idx]
    run_suno(model, tr, df, dt, sets["g"], seed, a.label, **cfg["suno"])
    return info


def evaluate(a, model, te, te_sub):
    """Per-class accuracy of every merged class and Acc on the other classes (zero-shot over the gallery)."""
    from evaluation.accuracy import cifar_correct
    y = te.targets[te_sub]
    per = {c: float(cifar_correct(model, te, te_sub[y == te.class_to_idx[c]]).mean()) for c in a.classes}
    other = te_sub[~np.isin(y, [te.class_to_idx[c] for c in a.classes])]
    return {"A_per_class": per, "A_g": float(cifar_correct(model, te, other).mean())}


# ============================================================
# MAIN
# ============================================================

def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {(r["method"], r["forget"], r["seed"]) for r in map(json.loads, open(path)) if r}


def main():
    a = parse()
    import torch
    from suno import config as C
    from suno import utils as U
    from suno.model import fresh_model, model_from_state
    cfg = C.load_config()
    cfg["smoke"] = a.smoke
    os.makedirs(a.out, exist_ok=True)
    U.setup(cfg)
    U.set_num_workers(0 if a.smoke else a.num_workers)
    log = U.Logger(os.path.join(a.out, "log.txt"))
    tr, te, tr_sub, te_sub, _ = load_data(a, cfg)
    log(f"\n##### merge {a.classes} -> '{a.label}' ({len(tr.coarse_names)}-way gallery) | forget {a.forget} | "
        f"seeds {a.seeds} | Stage 1: {a.s1_epochs} epoch(s), lambda_m {a.lambda_m:g} | {time.strftime('%Y-%m-%d %H:%M:%S')}"
        + (" | SMOKE" if a.smoke else ""))
    runs_path = os.path.join(a.out, "runs.jsonl")
    for seed in a.seeds:
        state = None
        for m in [m for m in METHODS if m in a.methods]:
            # pre-trained and Stage-1 models do not depend on the forget class: evaluated once per seed
            for forget in (a.forget if m == "suno" else ["-"]):
                if (m, forget, seed) in done_keys(runs_path):
                    continue
                t0 = time.time()
                log(f"\n--- {DISPLAY[m]} | forget {forget} | seed {seed} ---")
                extra = {}
                if m == "pretrained":
                    model = fresh_model()
                else:
                    if state is None:
                        state = stage1_state(a, tr, tr_sub, seed, log)
                    U.set_seed(seed)
                    model = model_from_state(state)
                    if m == "suno":
                        sets = index_sets(a, tr, tr_sub, forget)
                        extra = {"discovery": run_suno_direction(a, cfg, model, tr, sets, forget, seed, log),
                                 "size_D_f_true": int(len(sets["f"])), "size_D_h": int(len(sets["hom"])),
                                 "size_D_g": int(len(sets["g"]))}
                res = evaluate(a, model, te, te_sub)
                del model
                torch.cuda.empty_cache()
                run = {"method": m, "forget": forget, "seed": seed, "label": a.label, "classes": a.classes,
                       "s1_epochs": a.s1_epochs, "lambda_m": a.lambda_m, **res, **extra, "smoke": a.smoke,
                       "time_sec": time.time() - t0}
                with open(runs_path, "a") as f:
                    f.write(json.dumps(run) + "\n")
                log("  " + " ".join(f"{c}={v:.3f}" for c, v in res["A_per_class"].items())
                    + f" Acc={res['A_g']:.3f} ({run['time_sec']:.0f}s)")
    write_table(a, runs_path, log, n_other=len(tr.classes) - len(a.classes))


def write_table(a, runs_path, log, n_other):
    """table.md in the layout of paper Table C2: rows = merged classes + Acc; columns = pre-trained CLIP,
    Stage-1 model, SUNO forget <class> for every direction. Mean (± std over seeds when there are several)."""
    runs = [r for r in map(json.loads, open(runs_path)) if r and r["seed"] in a.seeds]
    cols = [("Pre-trained CLIP", "pretrained", "-"), ("Fine-tuned (Stage 1)", "original", "-")]
    cols += [(f"SUNO forget {f}", "suno", f) for f in a.forget]
    cols = [c for c in cols if any(r["method"] == c[1] and r["forget"] == c[2] for r in runs)]

    def cell(method, forget, key):
        v = [r["A_g"] if key == "A_g" else r["A_per_class"][key] for r in runs
             if r["method"] == method and r["forget"] == forget]
        return (f"{np.mean(v):.2f}" + (f" ± {np.std(v):.2f}" if len(v) > 1 else "")) if v else "–"

    lines = ["| " + a.label + " | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for key in list(a.classes) + ["A_g"]:
        name = key if key != "A_g" else f"Acc ({n_other} classes)"
        lines.append(f"| {name} | " + " | ".join(cell(c[1], c[2], key) for c in cols) + " |")
    disc = [r for r in runs if r["method"] == "suno"]
    notes = [f"SUNO forget {r['forget']} (seed {r['seed']}): K = {r['discovery']['k']}, |D_f| = "
             f"{r['discovery']['size_forget']}, purity {r['discovery']['purity']:.1f}%" for r in disc]
    md = (f"Synthetic homonym '{a.label}' = {' + '.join(a.classes)} on CIFAR-100; Stage 1 = merge objective, "
          f"{a.s1_epochs} epoch(s), lambda_m {a.lambda_m:g}; seeds {a.seeds}. Zero-shot accuracy (fraction).\n\n"
          + "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + ("\n" if notes else ""))
    with open(os.path.join(a.out, "table.md"), "w") as f:
        f.write(md)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"label": a.label, "classes": a.classes, "forget": a.forget, "seeds": a.seeds,
                   "s1_epochs": a.s1_epochs, "lambda_m": a.lambda_m, "runs": runs}, f, indent=1)
    log("\n" + md)


if __name__ == "__main__":
    main()

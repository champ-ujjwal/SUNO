#!/usr/bin/env python
"""
Shared experiment engine of the SUNO reproducibility package. Every main-table script and every ablation
config runs through this file.

    python scripts/run_unlearning.py --config configs/main/table1_homonym18k.yaml
    python scripts/run_unlearning.py --config configs/ablations/lora_rank/r16.yaml --seeds 0
    python scripts/run_unlearning.py --config ... --smoke                 # tiny subsets, 1 epoch / 2 steps
    python scripts/run_unlearning.py --config ... --print_config          # resolved config only (no torch)

Options: --config, --smoke, --seeds, --output_dir, --methods, --homonyms, --directions,
         --set key.sub=value ... (any config key), --num_workers, --print_config

Protocol (mia_evaluation.py:main, mia_all_homonyms.py:main, cifar100_class_unlearning.py:main)
    for every seed
        Stage 1 ('Original'): CLIP InfoNCE on (image, coarse prompt), LoRA on both towers, once per seed,
            cached in <output_root>/stage1_ckpt/<dataset>_<key>/ (key = hash of data, model, Stage-1 recipe and
            image set). stage1_objective: merge -> L_CLIP + lambda_m * L_ref (App. C.1, synthetic homonyms).
        for every task (homonym x forget sense) and every method
            D_f = training images of the forget sense, D_t = training images of the other senses of the homonym,
            D_g = training images of every other label (global retain)
            pretrained  CLIP + fresh LoRA, no training           original  the Stage-1 model (no unlearning)
            retrain     Stage 1 on the training set without D_f (reference)
            ga, graddiff, kl, fisher, emmn   baselines.run_baseline(D_f, retain = D_t U D_g)
            cliperase   cliperase.run_cliperase(D_f, retain = D_t U D_g)
            suno_p      suno.unlearn.run_suno with the ground-truth D_f / D_t / D_g
            suno        sense discovery on D_h = D_f U D_t (K-Means++, elbow K, M exemplars, nearest centroid),
                        then run_suno with the discovered D_f / D_t and the same D_g
            evaluation  accuracy (A_f / A_t / A_g), retrieval (Tables 5-6), lira (membership inference, all
                        senses) or mia_learned (learned logistic-regression attack on apple, mia_evaluation.py)
        Every method except retrain starts from suno.utils.set_seed(seed) + a copy of the Stage-1 model.

Exemplars of the forget sense for SUNO (exemplar_source, per sense overridable with exemplar_folder_senses)
    folder        $SUNO_EXEMPLAR_ROOT/<sense>/, the first M files in sorted order (mia_evaluation.py)
    first_train   <data_root>/train/<sense>/, the first M files in sorted order (resnet_bat_accuracy.py:
                  EXEMPLAR_DIR = TRAIN_ROOT/{sense}; used by the RN50 bat ablation, Table D3)
    random_train  M random training images of the forget sense, np.random.RandomState(seed)
                  (cifar100_class_unlearning.py); prototype from their embeddings
    random_test   M random duplicate-free test images of the forget sense, RandomState(1234 + seed) over all senses
                  (mia_all_homonyms.py); they are removed from the membership-inference non-members

Other modes: discovery_only (sense discovery statistics only, Table 10 / Fig. 4), imbalance.n_forget
(Sec. 7.9, Table 13; imbalance_ablation.py), single_sense (CIFAR-100 Table 2: SUNO == SUNO-P, SUNO row not run).

Outputs in the experiment folder: log.txt, config_resolved.yaml, runs.jsonl (one line per run; finished runs are
skipped when the command is repeated, except in --smoke), results.json (summary + runs + paper numbers),
table_summary.tex, table_per_direction.tex (+ mode-specific tables, + the table of the driver script).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import experiment_config as X  # noqa: E402  (puts the release root on sys.path)
from suno import config as C  # noqa: E402

DISPLAY = {
    "pretrained": "Pre-trained CLIP", "original": "Original (before unlearning)", "retrain": "Retrain",
    "ga": "GA", "graddiff": "GradDiff", "kl": "KL Minimization", "fisher": "Fisher", "emmn": "EMMN",
    "cliperase": "CLIPErase", "suno_p": "SUNO-P", "suno": "SUNO", "discovery": "Sense discovery",
}
METRICS = {
    "accuracy": ["A_f", "A_t", "A_g"],
    "retrieval": ["A_f", "A_t", "forgetQ_ap_with_apple", "forgetQ_ap_without_apple", "forgetQ_ap",
                  "forgetQ_p10", "forgetQ_p50", "targetQ_ap", "targetQ_p10"],
    "lira": ["A_f", "A_t", "A_g", "auc_offline", "auc_online"],
    "mia_learned": ["A_f", "A_t", "A_g", "mia_auc", "mia_efficacy", "auc_loss", "auc_m_entropy",
                    "attacker_strength_retain_auc"],
}
LONG_KEYS = ("per_query", "s_online_mem", "s_online_non", "s_offline_mem", "s_offline_non", "elbow_curve", "_roc")
SINGLE_SENSE_NOTE = ("not run: without a homonym the forget class has a single sense, so SUNO reduces to SUNO-P "
                     "(single_sense: true); the SUNO-P result is reported")


# ============================================================
# SMALL HELPERS (no torch)
# ============================================================

def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:          # pragma: no cover
        pass
    return str(o)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(path + ".tmp", path)


def safe_name(s):
    return str(s).replace(" ", "_").replace("/", "_")


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _mean_std(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


META_KEYS = {"seed", "n_train", "n_test", "time_sec", "n_forget", "n_retain", "cluster_time_sec"}


def run_metrics(run, keys):
    """Scalar metrics of one run: the numeric keys (without bookkeeping fields), A[<sense>] per-sense accuracies
    and the discovery statistics (discovery.<key>)."""
    out = {k: run[k] for k in keys if k not in META_KEYS and _finite(run.get(k))}
    for s, v in (run.get("A_per_sense") or {}).items():
        if _finite(v):
            out[f"A[{s}]"] = v
    for k, v in (run.get("discovery") or {}).items():
        if _finite(v):
            out[f"discovery.{k}"] = v
    return out


def aggregate(runs, seeds):
    """Mean over the runs of each seed, then mean/std over seeds, for the metrics present in every run."""
    if not runs:
        return {}
    mets = [run_metrics(r, list(r.keys())) for r in runs]
    keys = [k for k in mets[0] if all(k in m for m in mets)]
    per_seed = {}
    for s in seeds:
        ms = [m for r, m in zip(runs, mets) if r["seed"] == s]
        if ms:
            per_seed[s] = {k: sum(m[k] for m in ms) / len(ms) for k in keys}
    out = {"n_runs": len(runs), "n_seeds": len(per_seed)}
    for k in keys:
        mean, std = _mean_std([v[k] for v in per_seed.values()])
        out[k] = {"mean": mean, "std": std}
    return out


def method_order(methods):
    return [m for m in X.ALL_METHODS + ["discovery"] if m in methods]


def summarize(runs, seeds, keys=None, group="forget"):
    """{method: aggregate} and {method: {forget sense: aggregate}}."""
    methods = method_order({r["method"] for r in runs})
    summary, per_dir = {}, {}
    for m in methods:
        rs = [r for r in runs if r["method"] == m and r["seed"] in seeds]
        if not rs:
            continue
        summary[m] = aggregate(rs, seeds)
        per_dir[m] = {}
        for d in dict.fromkeys(r[group] for r in rs):
            per_dir[m][d] = aggregate([r for r in rs if r[group] == d], seeds)
    if keys is not None:
        for m in summary:
            summary[m] = {k: v for k, v in summary[m].items() if k in keys or k.startswith("n_")}
    return summary, per_dir


def fmt(cell, digits=3, pm=None):
    """'0.123' or '0.123$\\pm$0.010' (std shown when the value is a mean over >1 seed)."""
    if cell is None:
        return "--"
    s = f"{cell['mean']:.{digits}f}"
    if pm and cell.get("std") is not None:
        s += f"$\\pm${cell['std']:.{digits}f}"
    return s


def latex_table(path, caption, label, header, rows, colspec=None, notes=None, pre_header=None):
    """Write a booktabs table. rows: list of lists of cells, or the string 'midrule'."""
    colspec = colspec or ("l" + "c" * (len(header) - 1))
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{" + colspec + "}", r"\toprule"]
    lines += list(pre_header or [])
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(r"\midrule" if row == "midrule" else " & ".join(str(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    for n in notes or []:
        lines.append(r"\\[2pt]{\footnotesize " + n + "}")
    lines.append(r"\end{table}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def synthetic_homonym_module():
    """data/cifar100/synthetic_homonym.py, loaded by file path ('data' is not a package and the name is common)."""
    import importlib.util
    path = os.path.join(X.ROOT, "data", "cifar100", "synthetic_homonym.py")
    spec = importlib.util.spec_from_file_location("suno_synthetic_homonym", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tex_escape(s):
    return str(s).replace("_", r"\_")


REFERENCE_ROWS = ("pretrained", "original", "retrain")


def method_rows(methods, make_row):
    """Rows in package order: reference models (pre-trained / Original / Retrain), a midrule, the unlearning methods."""
    methods = method_order(methods)
    ref = [make_row(m) for m in methods if m in REFERENCE_ROWS]
    rest = [make_row(m) for m in methods if m not in REFERENCE_ROWS]
    return ref + (["midrule"] if ref and rest else []) + rest


def compare_with_paper(values, reference, keys):
    """values: {method: {key: {'mean': x, ...}}}; reference: {method: tuple aligned with keys}.
    Returns {method: {key: {'reproduced', 'paper', 'diff'}}} for the methods present in both."""
    out = {}
    for m, ref in reference.items():
        if m not in values:
            continue
        out[m] = {}
        for k, p in zip(keys, ref):
            v = values[m].get(k)
            if isinstance(v, dict) and "mean" in v:
                out[m][k] = {"reproduced": v["mean"], "paper": p, "diff": v["mean"] - p}
    return out


def log_comparison(log, title, comparison, keys):
    log(f"\n{title} (reproduced / paper)")
    log(f"{'Method':<30}" + "".join(f"{k:>18}" for k in keys))
    for m, d in comparison.items():
        log(f"{DISPLAY.get(m, m):<30}" + "".join(
            f"{d[k]['reproduced']:>10.3f} /{d[k]['paper']:>6.3f}" if k in d else f"{'--':>18}" for k in keys))


# ============================================================
# EXPERIMENT: data, tasks and index sets
# ============================================================

class Experiment:
    """Datasets, image subsets, forget tasks, Stage-1 models, exemplars and evaluation for one config."""

    def __init__(self, cfg, out_dir, log):
        import numpy as np
        from suno import data as D
        self.np = np
        self.cfg, self.out_dir, self.log = cfg, out_dir, log
        d = cfg["data"]
        self.kind = d["dataset"]
        self.mode = cfg["evaluation"]["mode"]
        self.smoke = bool(cfg.get("smoke"))
        self.tfm = D.make_transform(d["image_size"], d["mean"], d["std"])
        sm = cfg["smoke_settings"]
        if self.kind == "homonym18k":
            self.train_ds, self.test_ds = D.homonym_datasets(cfg, self.tfm)
            per_tr, per_te = sm["train_per_class"], sm["test_per_class"]
        else:
            root = cfg["paths"]["cifar_root"]
            if self.kind == "cifar100":
                self.train_ds, self.test_ds = D.Cifar100(True, self.tfm, root=root), D.Cifar100(False, self.tfm, root=root)
            else:
                merge = synthetic_homonym_module().get_merge(d["synthetic_homonym"])
                self.train_ds = D.MergedCifar100(True, self.tfm, merge, root=root)
                self.test_ds = D.MergedCifar100(False, self.tfm, merge, root=root)
            per_tr, per_te = sm["cifar_train_per_class"], sm["cifar_test_per_class"]
        assert list(self.train_ds.classes) == list(self.test_ds.classes), "train/test classes differ"
        excluded = getattr(self.train_ds, "excluded", [])
        self.tasks = self._tasks()
        if not self.tasks:
            raise ValueError("no forget task selected: check homonyms / directions")
        # images used: every image (smoke: the first per_tr / per_te of every class). The membership-inference
        # smoke run also keeps only the classes of the selected homonyms (mia_all_homonyms.py --smoke).
        self.subset_classes = list(self.train_ds.classes)
        if self.mode == "lira" and self.smoke:
            keep = {s for t in self.tasks for s in t["senses"]}
            self.subset_classes = [c for c in self.subset_classes if c in keep]
        if self.smoke:
            self.train_sub = np.concatenate([self.train_ds.idx_of(c)[:per_tr] for c in self.subset_classes])
            self.test_sub = np.concatenate([self.test_ds.idx_of(c)[:per_te] for c in self.subset_classes])
        else:
            self.train_sub = np.arange(len(self.train_ds))
            self.test_sub = np.arange(len(self.test_ds))
        log(f"  dataset {self.kind}" + (f" ({d['synthetic_homonym']})" if d.get("synthetic_homonym") else "")
            + f": {len(self.train_ds.classes)} classes, train {len(self.train_sub)} / test {len(self.test_sub)} images"
            + (f", excluded {excluded}" if excluded else "") + f"; {len(self.tasks)} forget task(s)")
        self._exemplar_cache = {}
        self._pools = None
        self._mia_pools = None
        self._eval_cache = {}

    # ---------------- tasks ----------------
    def _tasks(self):
        cfg, ds = self.cfg, self.train_ds
        dirs = cfg.get("directions")
        if isinstance(dirs, str):
            dirs = [dirs]
        dirs = None if dirs in (None, [], ["all"]) else [str(x).replace("_", " ") if self.kind != "homonym18k" else x
                                                         for x in dirs]
        homs = cfg.get("homonyms")
        if isinstance(homs, str):
            homs = [homs]
        homs = None if homs in (None, [], ["all"]) else list(homs)
        tasks = []
        if self.kind == "homonym18k":
            names = homs or ds.coarse_names
            for h in names:
                senses = ds.senses_of(h)
                if not senses:
                    raise ValueError(f"unknown homonym '{h}' (labels: {ds.coarse_names})")
                if len(senses) < 2 and homs is None:
                    continue                          # a label with one sense is not a homonym
                for f in senses:
                    if dirs is None or f in dirs:
                        tasks.append({"homonym": h, "label": h, "forget": f,
                                      "retain": [s for s in senses if s != f], "senses": senses})
        elif self.kind == "cifar100":
            for c in (dirs or homs or ds.classes):
                c = str(c).replace("_", " ")
                if c not in ds.class_to_idx:
                    raise ValueError(f"unknown CIFAR-100 class '{c}'")
                tasks.append({"homonym": c, "label": c, "forget": c, "retain": [], "senses": [c]})
        else:
            for label, members in ds.merge.items():
                if homs is not None and label not in homs:
                    continue
                for f in members:
                    if dirs is None or f in dirs:
                        tasks.append({"homonym": label, "label": label, "forget": f,
                                      "retain": [m for m in members if m != f], "senses": list(members)})
        if self.smoke:
            keep = list(dict.fromkeys(t["homonym"] for t in tasks))[:cfg["smoke_settings"]["max_homonyms"]]
            tasks = [t for t in tasks if t["homonym"] in keep]
        return tasks

    def task_sets(self, t):
        """Index sets of one task: f (D_f), t (D_t), g (D_g), hom (D_h = D_f U D_t), retain (D_t U D_g)."""
        np = self.np
        ds, tr = self.train_ds, self.train_sub
        if self.kind == "cifar100":
            from evaluation.accuracy import cifar_split
            f_idx, r_idx, te_f, te_r = cifar_split(ds, self.test_ds, t["forget"], tr, self.test_sub)
            return {"f": f_idx, "t": np.array([], dtype=int), "g": r_idx, "hom": f_idx, "retain": r_idx,
                    "te_f": te_f, "te_r": te_r}
        f_idx = np.intersect1d(ds.idx_of(t["forget"]), tr)
        t_idx = (np.intersect1d(np.concatenate([ds.idx_of(s) for s in t["retain"]]), tr) if t["retain"]
                 else np.array([], dtype=int))
        hom_all = (np.concatenate([ds.idx_of(s) for s in t["senses"]]) if self.kind == "homonym18k"
                   else ds.merged_idx(t["label"]))
        hom = np.intersect1d(hom_all, tr)
        return {"f": f_idx, "t": t_idx, "g": np.setdiff1d(tr, hom), "hom": hom, "retain": np.setdiff1d(tr, f_idx)}

    # ---------------- Stage 1 ----------------
    def stage1_state(self, name, idx, seed):
        from suno import stage1 as S1
        np, cfg = self.np, self.cfg
        merge = cfg["stage1_objective"] == "merge"
        sec = cfg["stage1_merge"] if merge else cfg["stage1"]
        desc = {"dataset": self.kind, "synthetic_homonym": cfg["data"].get("synthetic_homonym"),
                "classes": list(self.train_ds.classes),
                "transform": [cfg["data"]["image_size"], list(cfg["data"]["mean"]), list(cfg["data"]["std"])],
                "model": cfg["model"], "objective": cfg["stage1_objective"], "recipe": sec,
                "n_images": int(len(idx)), "images_sha1": hashlib.sha1(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()}
        key = hashlib.sha1(json.dumps(desc, sort_keys=True, default=str).encode()).hexdigest()[:12]
        ckpt_dir = S1.stage1_ckpt_dir(cfg, f"{self.kind}_{key}")
        if not self.smoke and not os.path.exists(os.path.join(ckpt_dir, "key.json")):
            write_json(os.path.join(ckpt_dir, "key.json"), desc)
        return S1.get_stage1(name, self.train_ds, idx, seed, sec["epochs"], ckpt_dir, self.log, lr=sec["lr"],
                             batch=sec["batch"], lambda_m=sec["lambda_m"] if merge else None)

    def stage1_seed(self, seed):
        fs = self.cfg.get("stage1_fixed_seed")
        return seed if fs is None else int(fs)

    # ---------------- exemplars and sense discovery ----------------
    def exemplar_source(self, sense):
        if sense in (self.cfg.get("exemplar_folder_senses") or []):
            return "folder"
        return self.cfg["exemplar_source"]

    def clean_pools(self, pool_dir=None):
        """Duplicate-free train / test images (evaluation.dedup; no exemplar folders, as mia_all_homonyms.py)."""
        if self._pools is None:
            from evaluation.dedup import build_clean_pools
            self._pools = build_clean_pools(self.train_ds, self.test_ds, self.train_sub, self.test_sub,
                                            pool_dir or self.out_dir, self.log, exemplar_glob=None)
        return self._pools

    def mia_learned_pools(self):
        """(directions, pools) of the learned membership-inference attack (mia_evaluation.py:main): clean pools
        with the forget-exemplar folders <exemplar_root>/<homonym>_* removed (build_clean_pools with
        EXEMPLAR_DIR.format(sense=f"{HOMONYM}_*")), members / non-members per forget sense (make_pools)."""
        if self._mia_pools is None:
            import glob
            from evaluation.dedup import build_clean_pools
            from evaluation.mia_learned import make_pools
            homs = sorted({t["homonym"] for t in self.tasks})
            if len(homs) != 1 or any(len(t["retain"]) != 1 for t in self.tasks):
                raise ValueError("evaluation.mode mia_learned needs exactly one two-sense homonym "
                                 "(mia_evaluation.py: apple)")
            dirs = {t["forget"]: (t["forget"], t["retain"][0]) for t in self.tasks}
            ex_glob = os.path.join(self.cfg["paths"]["exemplar_root"], f"{homs[0]}_*")
            if not glob.glob(ex_glob):
                self.log(f"  [WARN] no exemplar folders match '{ex_glob}': exemplar images are not removed from the pools")
            train_ok, test_ok = build_clean_pools(self.train_ds, self.test_ds, self.train_sub, self.test_sub,
                                                  self.out_dir, self.log, exemplar_glob=ex_glob)
            pools = make_pools(self.train_ds, self.test_ds, self.train_sub, self.test_sub, train_ok, test_ok, dirs)
            for d, p in pools.items():
                self.log(f"  [{d}] members |D_f^train|={len(p['mem_f'])}, non-members |D_f^test|={len(p['non_f'])}, "
                         f"attack-train retain {len(p['mem_r'])}/{len(p['non_r'])}")
            self._mia_pools = (dirs, pools)
        return self._mia_pools

    def random_test_exemplars(self, seed, n_ex):
        """(comb, {sense: comb indices}): M random clean test images per sense (mia_all_homonyms.py)."""
        if seed not in self._exemplar_cache:
            from suno.data import concat_datasets
            from suno.discovery import sample_exemplar_indices
            train_ok, test_ok = self.clean_pools()
            comb = concat_datasets(self.train_ds, self.test_ds)
            clean_te = len(self.train_ds) + self.test_sub[test_ok]
            self._exemplar_cache[seed] = (comb, sample_exemplar_indices(comb, clean_te, self.subset_classes, seed, n_ex))
        return self._exemplar_cache[seed]

    def discover(self, model, t, hom_idx, f_idx, seed):
        """SUNO sense discovery for task t on D_h = hom_idx. Returns (D_f, D_t, info)."""
        from suno import discovery as DI
        np, cfg = self.np, self.cfg
        disc = dict(cfg["discovery"])
        n_ex = disc.pop("num_exemplars")
        src = self.exemplar_source(t["forget"])
        if src == "first_train":
            # resnet_bat_accuracy.py: M.EXEMPLAR_DIR = TRAIN_ROOT/{sense} -> first M sorted training images
            ex_dir = os.path.join(C.train_root(cfg), t["forget"])
            df, dt, info = DI.suno_discover_forget_set(model, self.train_ds, hom_idx, t["forget"], self.tfm, seed,
                                                       self.log, homonym=t["label"], exemplar_dir=ex_dir,
                                                       num_exemplars=n_ex, **disc)
            info["exemplars"] = [os.path.basename(p) for p in DI.exemplar_paths(ex_dir, n_ex)]
        elif src == "folder":
            ex_dir = C.exemplar_dir(cfg, t["forget"])
            if not os.path.isdir(ex_dir):
                raise FileNotFoundError(
                    f"exemplar folder '{ex_dir}' not found. Create it with 'python data/homonym18k/build_splits.py "
                    f"exemplars --data-root $SUNO_DATA_ROOT --out $SUNO_EXEMPLAR_ROOT' (apple only) or use "
                    f"exemplar_source: random_train")
            df, dt, info = DI.suno_discover_forget_set(model, self.train_ds, hom_idx, t["forget"], self.tfm, seed,
                                                       self.log, homonym=t["label"], exemplar_dir=ex_dir,
                                                       num_exemplars=n_ex, **disc)
            info["exemplars"] = [os.path.basename(p) for p in DI.exemplar_paths(ex_dir, n_ex)]
        else:
            if src == "random_train":
                # cifar100_class_unlearning.py: rng = np.random.RandomState(seed); rng.choice(f_idx, M, replace=False)
                rng = np.random.RandomState(seed)
                ex_idx = np.sort(rng.choice(f_idx, min(n_ex, len(f_idx)), replace=False))
                ds = self.train_ds
            else:
                ds, ex = self.random_test_exemplars(seed, n_ex)
                ex_idx = ex[t["forget"]]
            df, dt, info = DI.suno_discover_forget_set_from_indices(model, ds, hom_idx, ex_idx, t["forget"], seed,
                                                                    self.log, **disc)
            info["exemplars"] = [int(i) for i in ex_idx]
        info["exemplar_source"] = src
        return df, dt, info

    # ---------------- methods ----------------
    def build_model(self, method, t, sets, seed, orig_state):
        """Model of one (method, task, seed): trained in place from the Stage-1 state. Returns (model, extra)."""
        from suno import model as Mo
        from suno import utils as U
        cfg = self.cfg
        if method == "pretrained":
            return Mo.fresh_model(), {}
        if method == "retrain":
            keep = sets.get("retrain", sets["retain"])
            return Mo.model_from_state(self.stage1_state(f"retrain_{safe_name(t['forget'])}", keep, seed)), {}
        U.set_seed(seed)
        model = Mo.model_from_state(orig_state)
        extra = {}
        if method == "original":
            pass
        elif method in X.BASELINE_METHODS:
            from baselines import run_baseline
            run_baseline(method, model, self.train_ds, sets["f"], sets["retain"], cfg, seed)
        elif method == "cliperase":
            from cliperase import run_cliperase
            run_cliperase(model, self.train_ds, sets["f"], sets["retain"], cfg, seed)
        elif method in ("suno_p", "suno"):
            from suno.unlearn import run_suno
            if method == "suno_p":
                df, dt = sets["f"], sets["t"]
            else:
                df, dt, extra = self.discover(model, t, sets["hom"], sets["f"], seed)
                extra = {"discovery": extra}
                if "recall_of" in sets:
                    extra["discovery"]["recall"] = float(100 * self.np.isin(sets["recall_of"], df).mean())
            run_suno(model, self.train_ds, df, dt, sets["g"], seed, t["label"], **cfg["suno"])
        else:
            raise ValueError(f"unknown method '{method}'")
        return model, extra

    # ---------------- evaluation ----------------
    def accuracy_from_correct(self, correct, t):
        from evaluation.accuracy import per_class_accuracy, split_accuracies
        ds = self.test_ds
        cls = ds.targets[self.test_sub]
        rids = [ds.class_to_idx[s] for s in t["retain"]]
        res = split_accuracies(correct, cls, ds.class_to_idx[t["forget"]], rids[0] if len(rids) == 1 else rids,
                               [ds.class_to_idx[s] for s in t["senses"]])
        if len(rids) > 1:
            pc = per_class_accuracy(correct, cls, [ds.class_to_idx[s] for s in t["senses"]])
            res["A_per_sense"] = {s: pc[ds.class_to_idx[s]] for s in t["senses"]}
        return res

    def homonym_correct(self, model):
        """Per-test-image coarse zero-shot correctness on Homonym18K. evaluation.precision float64 (default):
        evaluation.features.attack_features (mia_evaluation.py); float32: evaluation.accuracy.float32_correct
        (resnet_bat_accuracy.py:accuracies, the RN50 bat ablation)."""
        if self.cfg["evaluation"].get("precision", "float64") == "float32":
            from evaluation.accuracy import float32_correct
            return float32_correct(model, self.test_ds, self.test_sub)
        from evaluation.features import attack_features
        return attack_features(model, self.test_ds, self.test_sub)[1]

    def evaluate(self, model, t, sets, seed):
        np = self.np
        if self.mode == "retrieval":
            from evaluation.retrieval import evaluate_retrieval, load_queries
            q = load_queries(self.cfg["retrieval"].get("queries"))
            return evaluate_retrieval(model, self.test_ds, self.test_sub, t["forget"], t["retain"][0], q)
        if self.mode == "mia_learned":
            from evaluation.mia_learned import evaluate_model
            dirs, pools = self.mia_learned_pools()
            return evaluate_model(model, self.train_ds, self.test_ds, self.train_sub, self.test_sub, pools,
                                  t["forget"], seed, directions=dirs, homonym=t["homonym"])
        if self.mode == "lira":
            from evaluation.mia_lira import evaluate_target
            return evaluate_target(model, self.lira, self.phis, self.in_mask, t["forget"], t["retain"][0],
                                   t["homonym"], seed)
        if self.kind == "homonym18k":
            return self.accuracy_from_correct(self.homonym_correct(model), t)
        if self.kind == "cifar100":
            from evaluation.accuracy import cifar_accuracies
            return cifar_accuracies(model, self.test_ds, sets["te_f"], sets["te_r"])
        # merged-label CIFAR-100 (synthetic homonyms): per-sense accuracy over the merged label
        from evaluation.accuracy import cifar_correct
        ds, te = self.test_ds, self.test_sub
        per = {}
        for s in t["senses"]:
            per[s] = cifar_correct(model, ds, te[ds.targets[te] == ds.class_to_idx[s]])
        te_g = te[~np.isin(ds.targets[te], [ds.class_to_idx[s] for s in t["senses"]])]
        c_t = np.concatenate([per[s] for s in t["retain"]]) if t["retain"] else np.array([])
        return {"A_f": float(per[t["forget"]].mean()), "A_t": float(c_t.mean()) if len(c_t) else float("nan"),
                "A_g": float(cifar_correct(model, ds, te_g).mean()),
                "A_per_sense": {s: float(v.mean()) for s, v in per.items()}}

    def evaluate_cached(self, method, t, sets, seed, orig_state):
        """pretrained / original do not depend on the task: in accuracy mode on Homonym18K their per-image
        correctness is computed once per seed and reused for every task."""
        key = (method, seed)
        if not (self.mode == "accuracy" and self.kind == "homonym18k" and method in X.EVAL_ONLY_METHODS):
            return None
        if key not in self._eval_cache:
            model, _ = self.build_model(method, t, sets, seed, orig_state)
            self._eval_cache[key] = self.homonym_correct(model)
            del model
        return self.accuracy_from_correct(self._eval_cache[key], t)


# ============================================================
# RUN LOOPS
# ============================================================

class RunStore:
    """runs.jsonl with resume (skip finished keys) and smoke reset."""

    def __init__(self, path, smoke, extra_glob_dir=None):
        self.path = path
        if smoke and os.path.exists(path):
            os.remove(path)                                   # smoke runs never resume
        self.runs = []
        if os.path.exists(path):
            for line in open(path):
                try:
                    self.runs.append(json.loads(line))
                except ValueError:
                    continue
        self.done = {self.key(r) for r in self.runs}
        if extra_glob_dir is not None:                        # staged LiRA: shards written by other processes
            import glob
            for p in glob.glob(os.path.join(extra_glob_dir, "runs*.jsonl")):
                if os.path.abspath(p) == os.path.abspath(path):
                    continue
                for line in open(p):
                    try:
                        self.done.add(self.key(json.loads(line)))
                    except ValueError:
                        continue

    @staticmethod
    def key(r):
        return (r["method"], r.get("homonym"), r.get("forget"), r["seed"], r.get("n_forget"))

    def is_done(self, **k):
        return (k["method"], k.get("homonym"), k.get("forget"), k["seed"], k.get("n_forget")) in self.done

    def add(self, run):
        self.runs.append(run)
        self.done.add(self.key(run))
        with open(self.path, "a") as f:
            f.write(json.dumps(run, default=_json_default) + "\n")


def _log_run(log, run):
    s = f"  {DISPLAY.get(run['method'], run['method']):<30} forget {run.get('forget', ''):<18}"
    for k in ("A_f", "A_t", "A_g"):
        if _finite(run.get(k)):
            s += f" {k}={run[k]:.3f}"
    if "forgetQ_ap" in run:
        s += f" | F-mAP={run['forgetQ_ap']:.3f}"
    if "mia_auc" in run:
        s += f" | MIA-AUC={run['mia_auc']:.3f} MIA-Eff={run['mia_efficacy']:.3f}"
    if "auc_offline" in run:
        s += f" | AUC offline={run['auc_offline']:.3f} online={run['auc_online']:.3f}"
    if "discovery" in run:
        d = run["discovery"]
        s += f" | K={d.get('k')} |D_f|={d.get('size_forget')} purity={d.get('purity', float('nan')):.1f}%"
    log(s + f" ({run.get('time_sec', 0):.0f}s)")


def methods_to_run(cfg):
    methods = list(cfg["methods"])
    if cfg.get("single_sense") and "suno" in methods:
        methods = [m for m in methods if m != "suno"]
        if "suno_p" not in methods:
            methods.append("suno_p")
    return method_order(methods)


def run_tasks(ex, store, seed, methods, method_major=False):
    """Every (task, method) of one seed. Stage 1 is trained / loaded once, only if a method needs it."""
    import torch
    log = ex.log
    orig = {}

    def orig_state():
        if "s" not in orig:
            orig["s"] = ex.stage1_state("original", ex.train_sub, ex.stage1_seed(seed))
        return orig["s"]

    pairs = ([(m, t) for m in methods for t in ex.tasks] if method_major
             else [(m, t) for t in ex.tasks for m in methods])
    for m, t in pairs:
        if store.is_done(method=m, homonym=t["homonym"], forget=t["forget"], seed=seed):
            continue
        log(f"\n--- {DISPLAY[m]} | homonym {t['homonym']} | forget {t['forget']} | seed {seed} ---")
        t0 = time.time()
        sets = ex.task_sets(t)
        st = orig_state() if m not in ("pretrained", "retrain") else None
        res = ex.evaluate_cached(m, t, sets, seed, st)
        extra = {}
        if res is None:
            model, extra = ex.build_model(m, t, sets, seed, st)
            res = ex.evaluate(model, t, sets, seed)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        run = {"experiment": ex.cfg["experiment"], "method": m, "homonym": t["homonym"], "forget": t["forget"],
               "retain": t["retain"], "direction": t["forget"], "seed": seed,
               "n_train": int(len(ex.train_sub)), "n_test": int(len(ex.test_sub)),
               "size_D_f": int(len(sets["f"])), "size_D_t": int(len(sets["t"])), "size_D_g": int(len(sets["g"])),
               **res, **extra, "time_sec": time.time() - t0}
        store.add(run)
        _log_run(log, run)


# from imbalance_ablation.py:build_subset (M.HOMONYM / N_RETAIN -> arguments with the same meaning)
def build_subset(train_ds, forget_s, retain_s, n_forget, seed, smoke, homonym_name, n_retain=500):
    """Training indices: all non-apple images + n_forget forget-sense + N_RETAIN retain-sense images."""
    import numpy as np
    rng = np.random.RandomState(seed)
    f_all = rng.permutation(train_ds.idx_of(forget_s))           # same permutation for every n -> nested
    r_all = rng.permutation(train_ds.idx_of(retain_s))
    homonym = [c for c in train_ds.classes if c.split("_")[0] == homonym_name]
    others = np.concatenate([train_ds.idx_of(c) for c in train_ds.classes if c not in homonym])
    if smoke:
        scale = 500 // 12
        f_idx, r_idx = f_all[:max(2, n_forget // scale)], r_all[:12]
        others = np.concatenate([train_ds.idx_of(c)[:12] for c in train_ds.classes if c not in homonym])
    else:
        assert len(f_all) >= n_forget and len(r_all) >= n_retain
        f_idx, r_idx = f_all[:n_forget], r_all[:n_retain]
    return np.sort(f_idx), np.sort(r_idx), np.sort(others)


def run_imbalance(ex, store, seed, methods):
    """Sec. 7.9 (imbalance_ablation.py:main): forget-sense training images reduced to n_forget (nested random
    subsets), retained sense fixed at n_retain, test set unchanged. Stage 1 per size, or once on the balanced
    set (imbalance.stage1_once). The Stage-1 model of every size is also recorded as 'original'."""
    import numpy as np
    import torch
    from evaluation.accuracy import accuracies
    from suno import model as Mo
    cfg, log = ex.cfg, ex.log
    imb = cfg["imbalance"]
    n_retain = imb["n_retain"]
    for t in ex.tasks:
        assert len(t["retain"]) == 1, "the imbalance ablation needs two-sense homonyms"
    fixed = None
    if imb["stage1_once"]:   # the balanced set, canonical image order of the first direction (as the original)
        t0 = ex.tasks[0]
        f_all, r_all, g_all = build_subset(ex.train_ds, t0["forget"], t0["retain"][0], imb["stage1_n_forget"], seed,
                                           ex.smoke, t0["homonym"], n_retain)
        fixed = ex.stage1_state("imbalance_once", np.r_[g_all, f_all, r_all], ex.stage1_seed(seed))
    for t in ex.tasks:
        forget_s, retain_s = t["forget"], t["retain"][0]
        for n in imb["n_forget"]:
            todo = [m for m in methods if not store.is_done(method=m, homonym=t["homonym"], forget=forget_s,
                                                              seed=seed, n_forget=n)]
            if not todo and store.is_done(method="original", homonym=t["homonym"], forget=forget_s, seed=seed,
                                          n_forget=n):
                continue
            log(f"\n================ forget {forget_s} : retain {retain_s} = {n} : {n_retain} (seed {seed}) ===")
            f_idx, r_idx, g_idx = build_subset(ex.train_ds, forget_s, retain_s, n, seed, ex.smoke, t["homonym"],
                                               n_retain)
            train_idx = np.r_[g_idx, f_idx, r_idx]
            homonym_idx = np.sort(np.r_[f_idx, r_idx])
            stage1 = fixed if fixed is not None else ex.stage1_state(f"imbalance_{safe_name(forget_s)}_n{n}",
                                                                     train_idx, ex.stage1_seed(seed))
            sets = {"f": f_idx, "t": r_idx, "g": g_idx, "hom": homonym_idx, "retain": np.r_[g_idx, r_idx],
                    "retrain": np.r_[g_idx, r_idx], "recall_of": f_idx}
            base_run = {"experiment": cfg["experiment"], "homonym": t["homonym"], "forget": forget_s,
                        "retain": t["retain"], "direction": forget_s, "seed": seed, "n_forget": n,
                        "n_retain": n_retain, "size_D_f": int(len(f_idx)), "size_D_t": int(len(r_idx)),
                        "size_D_g": int(len(g_idx))}
            if not store.is_done(method="original", homonym=t["homonym"], forget=forget_s, seed=seed, n_forget=n):
                base = Mo.model_from_state(stage1)
                acc0 = accuracies(base, ex.test_ds, ex.test_sub, forget_s, retain_s, t["homonym"])
                del base
                store.add({**base_run, "method": "original", **acc0})
                _log_run(log, {**base_run, "method": "original", **acc0})
            for m in todo:
                if m == "original":
                    continue
                t0 = time.time()
                model, extra = ex.build_model(m, t, sets, seed, stage1)
                acc = accuracies(model, ex.test_ds, ex.test_sub, forget_s, retain_s, t["homonym"])
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                run = {**base_run, "method": m, **acc, **extra, "time_sec": time.time() - t0}
                store.add(run)
                _log_run(log, run)


def run_discovery_only(ex, store, seed):
    """Sense discovery without unlearning (Table 10 clustering ablation, Fig. 4 elbow plot). With folder exemplars,
    the elbow K and the single-cluster rule this is suno.discovery.discover_senses (silhouette / ARI / NMI / purity /
    coverage; sense_discovery_clustering_ablation.py); otherwise the SUNO discovery used for unlearning."""
    from suno import discovery as DI
    from suno import model as Mo
    from suno import utils as U
    cfg, log = ex.cfg, ex.log
    disc = cfg["discovery"]
    state = None
    for t in ex.tasks:
        if store.is_done(method="discovery", homonym=t["homonym"], forget=t["forget"], seed=seed):
            continue
        if state is None:
            state = ex.stage1_state("original", ex.train_sub, ex.stage1_seed(seed))
        U.set_seed(seed)
        model = Mo.model_from_state(state)
        t0 = time.time()
        sets = ex.task_sets(t)
        src = ex.exemplar_source(t["forget"])
        if (src == "folder" and disc["k"] is None and disc["rule"] == "single" and not disc["normalize_centroids"]
                and ex.kind == "homonym18k"):
            plot_dir = os.path.join(ex.out_dir, "elbow", safe_name(t["forget"]), f"seed{seed}")
            _, _, _, stats = DI.discover_senses(disc["method"], model, ex.train_ds, ex.tfm, seed, plot_dir, log,
                                                bool(cfg["plot_elbow"]), t["label"], t["forget"],
                                                C.exemplar_dir(cfg, t["forget"]), num_exemplars=disc["num_exemplars"],
                                                k_range=disc["k_range"], fallback_k=disc["fallback_k"])
        else:
            if cfg["plot_elbow"]:
                log("  [note] plot_elbow is written only for folder exemplars with the elbow K and the single rule")
            _, _, stats = ex.discover(model, t, sets["hom"], sets["f"], seed)
        del model
        run = {"experiment": cfg["experiment"], "method": "discovery", "discovery_method": disc["method"],
               "homonym": t["homonym"], "forget": t["forget"], "retain": t["retain"], "direction": t["forget"],
               "seed": seed, **stats, "time_sec": time.time() - t0}
        store.add(run)
        log(f"  discovery [{disc['method']}] forget {t['forget']} seed {seed}: "
            + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()
                        if k not in LONG_KEYS and not isinstance(v, (list, dict))))


def run_lira(ex, cfg, out_dir, log, methods):
    """Membership inference with shared-shadow LiRA (mia_all_homonyms.py:main; staged use via lira.stage)."""
    from evaluation import mia_lira as L
    lc = cfg["lira"]
    stage, k = lc["stage"], int(lc["shadows"])
    s1 = cfg["stage1"]
    epochs = s1["epochs"]
    senses = ex.subset_classes
    for t in ex.tasks:
        assert len(t["retain"]) == 1, "LiRA evaluation needs two-sense homonyms"
    methods = [m for m in methods if m != "retrain"] + (["retrain"] if "retrain" in methods else [])
    all_runs = []
    for seed in cfg["seeds"]:
        lira_dir = out_dir if len(cfg["seeds"]) == 1 else os.path.join(out_dir, f"seed{seed}")
        os.makedirs(os.path.join(lira_dir, "shadows"), exist_ok=True)
        if stage == "table":
            runs = L.load_runs(lira_dir)
            missing = L.missing_runs(runs, methods, [t["forget"] for t in ex.tasks])
            assert not missing, f"{len(missing)} (method, sense) runs missing, e.g. {missing[:5]}: table NOT written"
            L.write_table(runs, senses, lira_dir, log, epochs, display=DISPLAY, seed=seed)
            all_runs += runs
            continue
        ex._pools = None
        train_ok, test_ok = ex.clean_pools(lira_dir)
        if stage == "prep":
            continue
        lira = L.prepare_lira(ex.train_ds, ex.test_ds, ex.train_sub, ex.test_sub, train_ok, test_ok, seed, log,
                              senses=senses, n_ex=cfg["discovery"]["num_exemplars"])
        if stage == "original":
            ex.stage1_state("original", ex.train_sub, ex.stage1_seed(seed))
            log("  Original Stage-1 model ready")
            continue
        if stage == "shadow":
            L.train_shadows(lira["comb"], lira["pool"], lira["dirty"], k, epochs, lira_dir, log,
                            only=lc.get("shadow_ids"), staged=True, lr=s1["lr"], batch=s1["batch"])
            continue
        staged = stage != "all"
        phis, in_mask = L.train_shadows(lira["comb"], lira["pool"], lira["dirty"], k, epochs, lira_dir, log,
                                        staged=staged, must_exist=staged, lr=s1["lr"], batch=s1["batch"])
        log(f"  shadows ready: each image IN for {in_mask.sum(0).min()}-{in_mask.sum(0).max()} of {k}")
        ex.lira, ex.phis, ex.in_mask = lira, phis, in_mask
        ex._exemplar_cache[seed] = (lira["comb"], lira["exemplars"])
        runs_path = os.path.join(lira_dir, f"runs_{lc['tag']}.jsonl" if lc.get("tag") else "runs.jsonl")
        store = RunStore(runs_path, ex.smoke, extra_glob_dir=lira_dir if staged else None)
        run_tasks(ex, store, seed, methods, method_major=True)       # method-major, retrain last (original order)
        if not staged:
            L.write_table(store.runs, senses, lira_dir, log, epochs, display=DISPLAY, seed=seed)
        all_runs += store.runs
    return all_runs


# ============================================================
# OUTPUTS
# ============================================================

def write_generic_tables(cfg, runs, summary, per_dir, out_dir):
    """table_summary.tex (mean over all tasks) and table_per_direction.tex (one column group per forget sense)."""
    mode = cfg["evaluation"]["mode"]
    pm = len(cfg["seeds"]) > 1
    files = []
    methods = [m for m in method_order(summary) if m != "discovery"]
    if methods:
        keys = [k for k in METRICS[mode] if any(k in summary[m] for m in methods)]
        rows = [[DISPLAY[m] + (r"$^\dagger$" if summary[m].get("derived_from") else "")]
                + [fmt(summary[m].get(k), pm=pm) for k in keys] for m in methods]
        notes = [r"$^\dagger$ " + SINGLE_SENSE_NOTE] if any(summary[m].get("derived_from") for m in methods) else None
        files.append(latex_table(os.path.join(out_dir, "table_summary.tex"),
                                 f"{tex_escape(cfg['experiment'])}: mean over all forget tasks"
                                 + (f" and {len(cfg['seeds'])} seeds (mean$\\pm$std over seeds)" if pm else ""),
                                 f"tab:{safe_name(cfg['experiment'])}_summary",
                                 ["Method"] + [tex_escape(k) for k in keys], rows, notes=notes))
        dirs = list(dict.fromkeys(d for m in methods for d in per_dir.get(m, {})))
        if len(dirs) > 1 and mode != "lira":
            keys = [k for k in ("A_f", "A_t", "A_g") if any(k in summary[m] for m in methods)]
            pre = [" & " + " & ".join(r"\multicolumn{%d}{c}{forget %s}" % (len(keys), tex_escape(d)) for d in dirs)
                   + r" \\"]
            rows = [[DISPLAY[m]] + [fmt(per_dir[m].get(d, {}).get(k), pm=pm) for d in dirs for k in keys]
                    for m in methods]
            files.append(latex_table(os.path.join(out_dir, "table_per_direction.tex"),
                                     f"{tex_escape(cfg['experiment'])}: per forget sense",
                                     f"tab:{safe_name(cfg['experiment'])}_per_direction",
                                     ["Method"] + [tex_escape(k) for _ in dirs for k in keys], rows, pre_header=pre))
    if "discovery" in summary:
        stats = [k for k in ("k_selected", "k", "silhouette", "ari", "nmi", "purity", "coverage", "size_forget",
                             "size_target_retain") if k in summary["discovery"]]
        rows = [[tex_escape(d)] + [fmt(per_dir["discovery"][d].get(k), digits=3, pm=pm) for k in stats]
                for d in per_dir["discovery"]]
        files.append(latex_table(os.path.join(out_dir, "table_discovery.tex"),
                                 f"Sense discovery ({tex_escape(cfg['discovery']['method'])})",
                                 f"tab:{safe_name(cfg['experiment'])}_discovery",
                                 ["Forget sense"] + [tex_escape(k) for k in stats], rows))
    return files


def write_imbalance_table(cfg, runs, out_dir):
    """Mean over directions and seeds per (method, n_forget) (EACL/imbalance summary layout)."""
    sizes = list(cfg["imbalance"]["n_forget"])
    methods = method_order({r["method"] for r in runs})
    out = {}
    for m in methods:
        out[m] = {}
        for n in sizes:
            rs = [r for r in runs if r["method"] == m and r.get("n_forget") == n]
            if rs:
                out[m][n] = aggregate(rs, cfg["seeds"])
    keys = ["A_f", "A_t", "A_g"]
    rows = [[f"{n}:{cfg['imbalance']['n_retain']}"] + [fmt(out[m].get(n, {}).get(k)) for m in methods for k in keys]
            for n in sizes]
    pre = [" & " + " & ".join(r"\multicolumn{3}{c}{%s}" % DISPLAY[m] for m in methods) + r" \\"]
    latex_table(os.path.join(out_dir, "table_imbalance.tex"),
                "Sense imbalance (forget : target-retain training images), mean over both forget directions",
                f"tab:{safe_name(cfg['experiment'])}_imbalance",
                ["forget:retain"] + [k for _ in methods for k in keys], rows, pre_header=pre)
    return {m: {str(n): v for n, v in d.items()} for m, d in out.items()}


def slim(run):
    return {k: v for k, v in run.items() if k not in LONG_KEYS}


# ============================================================
# ENTRY POINTS
# ============================================================

def run_experiment(cfg, out_dir, post=None, num_workers=None):
    """Run one experiment config end to end; returns the results dict (also written to results.json)."""
    import torch  # noqa: F401  (fail early with a clear error if the environment is incomplete)
    from suno import model as Mo
    from suno import utils as U
    os.makedirs(out_dir, exist_ok=True)
    U.setup(cfg)
    if num_workers is not None:
        U.set_num_workers(num_workers)
    log = U.Logger(os.path.join(out_dir, "log.txt"))
    log(f"\n##### {cfg['experiment']} | {time.strftime('%Y-%m-%d %H:%M:%S')} on {U.DEVICE}"
        + (" | SMOKE" if cfg.get("smoke") else "") + f" | seeds {cfg['seeds']} | methods {cfg['methods']}")
    C.save_config(cfg, os.path.join(out_dir, "config_resolved.yaml"))
    if str(cfg["model"]["backbone"]).upper().startswith("RN"):
        Mo.check_lora_is_active(log)
    ex = Experiment(cfg, out_dir, log)
    methods = methods_to_run(cfg)
    mode = cfg["evaluation"]["mode"]
    extra_out = {}

    if mode == "lira":
        runs = run_lira(ex, cfg, out_dir, log, methods)
        if cfg["lira"]["stage"] in ("prep", "original", "shadow"):
            log(f"  lira.stage={cfg['lira']['stage']} finished")
            return {"stage": cfg["lira"]["stage"]}
    else:
        store = RunStore(os.path.join(out_dir, "runs.jsonl"), ex.smoke)
        for seed in cfg["seeds"]:
            log(f"\n================ SEED {seed} ================")
            if cfg.get("discovery_only"):
                run_discovery_only(ex, store, seed)
            elif cfg["imbalance"].get("n_forget"):
                run_imbalance(ex, store, seed, methods)
            else:
                run_tasks(ex, store, seed, methods)
        runs = store.runs
        if cfg["imbalance"].get("n_forget") and not cfg.get("discovery_only"):
            extra_out["imbalance"] = write_imbalance_table(cfg, runs, out_dir)

    runs = [r for r in runs if r["seed"] in cfg["seeds"]]
    if cfg.get("single_sense") and "suno" in cfg["methods"]:
        runs = runs + [dict(r, method="suno", derived_from="suno_p", note=SINGLE_SENSE_NOTE)
                       for r in runs if r["method"] == "suno_p"]
    summary, per_dir = summarize(runs, cfg["seeds"])
    for m in summary:
        if any(r.get("derived_from") for r in runs if r["method"] == m):
            summary[m]["derived_from"] = "suno_p"
            summary[m]["note"] = SINGLE_SENSE_NOTE
    files = write_generic_tables(cfg, runs, summary, per_dir, out_dir)
    results = {"experiment": cfg["experiment"], "smoke": bool(cfg.get("smoke")), "seeds": cfg["seeds"],
               "methods": cfg["methods"], "tasks": [{k: t[k] for k in ("homonym", "forget", "retain")} for t in ex.tasks],
               "summary": summary, "per_direction": per_dir, **extra_out}
    if post is not None:
        results.update(post(cfg, runs, summary, per_dir, out_dir, log) or {})
    results["runs"] = [slim(r) for r in runs]
    results["config"] = cfg
    write_json(os.path.join(out_dir, "results.json"), results)
    log(f"\nSaved {out_dir}/results.json, runs.jsonl, " + ", ".join(os.path.basename(f) for f in files))
    return results


def build_parser(description=None, default_config=None):
    ap = argparse.ArgumentParser(description=description or __doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=default_config, required=default_config is None,
                    help="experiment YAML (configs/main/*.yaml or configs/ablations/*/*.yaml)")
    ap.add_argument("--smoke", action="store_true",
                    help="code-path test: tiny image subsets, 1 seed, 1 homonym, 1 epoch / 2 steps per loop")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="override the config seeds")
    ap.add_argument("--output_dir", default=None,
                    help="results folder (default <paths.output_root>/<output_dir of the config>)")
    ap.add_argument("--methods", nargs="+", default=None, choices=X.ALL_METHODS)
    ap.add_argument("--homonyms", nargs="+", default=None)
    ap.add_argument("--directions", nargs="+", default=None, help="forget senses / classes")
    ap.add_argument("--set", nargs="+", default=[], dest="overrides", metavar="KEY=VALUE",
                    help="config overrides, e.g. --set suno.epochs=5 discovery.num_exemplars=3")
    ap.add_argument("--num_workers", type=int, default=None, help="DataLoader workers (default 8)")
    ap.add_argument("--print_config", action="store_true", help="print the resolved config and exit (no torch)")
    return ap


def main(argv=None, default_config=None, description=None, post=None, prepare=None):
    args = build_parser(description, default_config).parse_args(argv)
    cfg = X.load_experiment_config(args.config, args.overrides, seeds=args.seeds, methods=args.methods,
                                   homonyms=args.homonyms, directions=args.directions, smoke=args.smoke)
    if prepare is not None:
        cfg = X.validate(prepare(cfg))
    out_dir = X.experiment_dir(cfg, args.output_dir)
    if args.print_config:
        print(X.dumps(cfg))
        print(f"# output folder: {out_dir}")
        return cfg
    return run_experiment(cfg, out_dir, post=post, num_workers=args.num_workers)


if __name__ == "__main__":
    main()

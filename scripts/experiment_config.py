"""
Experiment-level configuration for the scripts in ``scripts/`` (standard library + PyYAML only).

``suno.config.load_config`` merges DEFAULTS <- YAML <- environment <- overrides for the sections read by the
core package (paths, data, model, stage1, stage1_merge, suno, discovery, baselines, seeds, smoke). The
experiment runners read some more keys; their defaults are in :data:`EXPERIMENT_DEFAULTS` and are filled in
underneath the loaded config (a key set in a YAML file or on the command line always wins).

Experiment keys
    experiment              run name (log header, results.json)
    output_dir              results folder, relative to paths.output_root (``--output_dir`` replaces it)
    homonyms                list of coarse labels, or null = every homonym of the dataset
    directions              list of forget senses (classes), or null = every sense of the selected homonyms.
                            For CIFAR-100 class unlearning: the forget classes ("all" = the 100 classes).
    methods                 subset of pretrained, original, retrain, ga, graddiff, kl, fisher, emmn, cliperase,
                            suno_p, suno ([] together with discovery_only)
    discovery_only          run sense discovery only (no unlearning); writes the discovery statistics
    plot_elbow              discovery_only: write the elbow plot of every (seed, forget sense)
    exemplar_source         folder | first_train | random_train | random_test (see run_unlearning.py)
    exemplar_folder_senses  senses that use the exemplar folder even when exemplar_source is random_*
                            (Table 1: the hand-picked apple exemplars of data/homonym18k/exemplars.json)
    imbalance               n_forget (list or null), n_retain, stage1_once, stage1_n_forget (Sec. 7.9)
    data.dataset            homonym18k | cifar100 | cifar100_merged; data.synthetic_homonym (CIFAR merge name)
    stage1_objective        clip (suno.stage1.train_stage1) | merge (train_stage1_merge, section stage1_merge)
    stage1_fixed_seed       null = Stage 1 trained with every seed; an int = one Stage-1 model (this seed)
                            shared by all seeds (clustering ablation, Table 10)
    single_sense            true for class unlearning without a homonym (CIFAR-100 Table 2): SUNO == SUNO-P, the
                            SUNO row is not run and is reported as the SUNO-P result (flagged in the outputs)
    evaluation.mode         accuracy | retrieval | lira | mia_learned (learned attack on apple, mia_evaluation.py)
    evaluation.precision    float64 (default; mia_evaluation.attack_features correctness) | float32
                            (resnet_bat_accuracy.py:accuracies; Homonym18K accuracy mode, RN50 bat ablation)
    retrieval.*             queries file (null = evaluation/queries_apple.json), table6_direction
    lira.*                  shadows, stage, shadow_ids (staged / multi-GPU runs, see table12_mia_lira.py)
    smoke_settings.*        what --smoke shrinks (images per class, number of homonyms, shadows, ...)
"""

import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from suno import config as C  # noqa: E402  (stdlib + PyYAML only)

ALL_METHODS = ["pretrained", "original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase",
               "suno_p", "suno"]
BASELINE_METHODS = ["ga", "graddiff", "kl", "fisher", "emmn"]
EVAL_ONLY_METHODS = ["pretrained", "original"]          # no training after Stage 1
EXEMPLAR_SOURCES = ["folder", "first_train", "random_train", "random_test"]
DATASETS = ["homonym18k", "cifar100", "cifar100_merged"]
EVAL_MODES = ["accuracy", "retrieval", "lira", "mia_learned"]

EXPERIMENT_DEFAULTS = {
    "experiment": "run",
    "output_dir": "run",
    "homonyms": None,
    "directions": None,
    "methods": ["original", "ga", "graddiff", "kl", "fisher", "emmn", "cliperase", "suno_p", "suno"],
    "discovery_only": False,
    "plot_elbow": False,
    "exemplar_source": "random_train",
    "exemplar_folder_senses": [],
    "imbalance": {
        "n_forget": None,            # list of forget-sense sizes; null = no imbalance ablation
        "n_retain": 500,             # imbalance_ablation.py:N_RETAIN
        "stage1_once": False,
        "stage1_n_forget": 500,      # imbalance_ablation.py: max(FORGET_SIZES), size of the Stage-1-once set
    },
    "data": {"dataset": "homonym18k", "synthetic_homonym": None},
    "stage1_objective": "clip",
    "stage1_fixed_seed": None,
    "single_sense": False,
    "evaluation": {"mode": "accuracy", "precision": "float64"},   # precision: float32 = resnet_bat_accuracy.py
    "retrieval": {"queries": None, "table6_direction": "apple_fruit"},
    "lira": {
        "shadows": 16,               # mia_all_homonyms.py --shadows default
        "stage": "all",              # all | prep | shadow | original | run | table
        "shadow_ids": None,          # stage shadow: train only these shadow ids (one process per GPU)
        "tag": None,                 # stage run: results go to runs_<tag>.jsonl
    },
    "smoke_settings": {
        "train_per_class": 12,       # mia_evaluation.py --smoke: 12 train / 6 test images per class
        "test_per_class": 6,
        "cifar_train_per_class": 20,  # cifar100_class_unlearning.py --smoke: 20 train / 5 test per class
        "cifar_test_per_class": 5,
        "max_homonyms": 1,           # number of homonyms (CIFAR: forget classes) kept in smoke mode
        "shadows": 4,                # mia_all_homonyms.py --smoke
        "max_imbalance_sizes": 2,
    },
}


def with_experiment_defaults(cfg):
    """Fill the experiment-level keys that the loaded config does not set."""
    return C.deep_merge(EXPERIMENT_DEFAULTS, cfg)


def apply_smoke(cfg):
    """--smoke: tiny subsets (applied by the engine), 1 seed, 1 epoch / 2 steps everywhere (suno.utils.SMOKE).
    Exception: CLIPErase keeps its epochs (2 steps each), as run_cliperase under mia_evaluation.py --smoke."""
    cfg["smoke"] = True
    cfg["seeds"] = list(cfg["seeds"])[:1]
    cfg["stage1"]["epochs"] = 1
    cfg["stage1_merge"]["epochs"] = 1
    for name, sec in cfg["baselines"].items():
        if name != "cliperase":          # mia_evaluation.py --smoke keeps CLIPErase's epochs (limited(): 2 steps each)
            sec["epochs"] = 1
    cfg["lira"]["shadows"] = cfg["smoke_settings"]["shadows"]
    imb = cfg["imbalance"]
    if imb.get("n_forget"):
        imb["n_forget"] = list(imb["n_forget"])[:cfg["smoke_settings"]["max_imbalance_sizes"]]
    return cfg


def validate(cfg):
    """Static checks of the experiment keys (no torch)."""
    errors = []
    for m in cfg["methods"]:
        if m not in ALL_METHODS:
            errors.append(f"unknown method '{m}' (choose from {ALL_METHODS})")
    if not cfg["methods"] and not cfg["discovery_only"] and cfg["evaluation"]["mode"] != "lira":
        errors.append("methods is empty: set discovery_only: true or list methods")
    if cfg["exemplar_source"] not in EXEMPLAR_SOURCES:
        errors.append(f"exemplar_source must be one of {EXEMPLAR_SOURCES}")
    if cfg["data"]["dataset"] not in DATASETS:
        errors.append(f"data.dataset must be one of {DATASETS}")
    if cfg["data"]["dataset"] == "cifar100_merged" and not cfg["data"].get("synthetic_homonym"):
        errors.append("data.dataset cifar100_merged needs data.synthetic_homonym")
    if cfg["evaluation"]["mode"] not in EVAL_MODES:
        errors.append(f"evaluation.mode must be one of {EVAL_MODES}")
    if cfg["evaluation"]["mode"] != "accuracy" and cfg["data"]["dataset"] != "homonym18k":
        errors.append("retrieval / lira / mia_learned evaluation is implemented for homonym18k only")
    if cfg["evaluation"].get("precision", "float64") not in ("float64", "float32"):
        errors.append("evaluation.precision must be float64 or float32")
    if cfg["stage1_objective"] not in ("clip", "merge"):
        errors.append("stage1_objective must be clip or merge")
    if cfg["imbalance"].get("n_forget") and cfg["data"]["dataset"] != "homonym18k":
        errors.append("the imbalance ablation is implemented for homonym18k only")
    if cfg["discovery"]["rule"] not in ("single", "gap"):
        errors.append("discovery.rule must be single or gap")
    if errors:
        raise ValueError("invalid config:\n  " + "\n  ".join(errors))
    return cfg


def load_experiment_config(path, overrides=None, seeds=None, methods=None, homonyms=None, directions=None,
                           smoke=False):
    """suno.config.load_config + experiment defaults + command-line shortcuts (+ smoke settings)."""
    cfg = with_experiment_defaults(C.load_config(path, overrides))
    if seeds is not None:
        cfg["seeds"] = [int(s) for s in seeds]
    if methods is not None:
        cfg["methods"] = list(methods)
    if homonyms is not None:
        cfg["homonyms"] = list(homonyms)
    if directions is not None:
        cfg["directions"] = list(directions)
    if smoke or cfg.get("smoke"):
        apply_smoke(cfg)
    return validate(cfg)


def experiment_dir(cfg, output_dir=None):
    """Output folder: --output_dir as given, else <paths.output_root>/<output_dir> (+ '_smoke')."""
    if output_dir:
        d = output_dir
    else:
        d = os.path.join(cfg["paths"]["output_root"], cfg["output_dir"])
        if cfg.get("smoke"):
            d = d.rstrip("/\\") + "_smoke"
    return d


def dumps(cfg):
    """Resolved config as YAML (or JSON) text."""
    if C.yaml is not None:
        return C.yaml.safe_dump(cfg, sort_keys=False)
    return json.dumps(cfg, indent=2)


def default_config_path(name):
    """configs/main/<name> inside the release folder."""
    return os.path.join(ROOT, "configs", "main", name)


def copy_cfg(cfg):
    return copy.deepcopy(cfg)

"""
Configuration for the SUNO reproducibility package.

Defaults are the constants of the consolidated research code (mia_evaluation.py,
sense_discovery_clustering_ablation.py, PAPERWORK/lora.py). Experiment YAML files only
override what differs; every key that is not set keeps the value below.

Paths are never hard-coded. They come, in increasing priority, from
    1. the built-in relative fallbacks below,
    2. the YAML file (``paths:`` section, ``$VARS`` are expanded),
    3. environment variables,
    4. explicit ``overrides`` passed to :func:`load_config` (e.g. from the command line).

    SUNO_DATA_ROOT      dataset root that contains ``train/`` and ``test/`` (one folder per sense)
    SUNO_CIFAR_ROOT     torchvision CIFAR-100 root (downloaded with download=True if missing)
    SUNO_OUTPUT_ROOT    where logs, results and Stage-1 checkpoint caches go (default ./outputs)
    SUNO_EXEMPLAR_ROOT  folder with one sub-folder of forget exemplars per sense (``<root>/<sense>/*.jpg``)

This module imports only the standard library and PyYAML, so it can be used without torch.
"""

import copy
import json
import os

try:
    import yaml
except ImportError:          # pragma: no cover - PyYAML is in requirements; JSON configs still work
    yaml = None

# ============================================================
# CONSTANTS OF THE ORIGINAL CODE (module-level, used as keyword defaults)
# ============================================================

# CLIP backbone + LoRA (PAPERWORK/lora.py, PAPERWORK/utils.py)
BACKBONE = "ViT-B/32"
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["c_fc", "c_proj"]

# Image transform (mia_evaluation.py main): Resize((224, 224)) + rounded CLIP mean/std
IMAGE_SIZE = 224
NORM_MEAN = (0.481, 0.457, 0.408)
NORM_STD = (0.268, 0.261, 0.275)

# Stage 1 (alignment), mia_evaluation.py
STAGE1_EPOCHS = 1
STAGE1_LR = 1e-5
STAGE1_BATCH = 32
# Synthetic-homonym Stage 1 (App. C.1): L_CLIP + lambda_m * L_ref; lambda_m from the legacy reptile code
STAGE1_LAMBDA_M = 40.0

# SUNO (Eq. 9), mia_evaluation.py
SUNO_EPOCHS = 17
SUNO_LR = 5e-5
SUNO_BATCH = 32
LAMBDA_F, LAMBDA_T, LAMBDA_G = 1.0, 5.0, 3.0
SUNO_GRAD_CLIP = 1.0

# Sense discovery, mia_evaluation.py / sense_discovery_clustering_ablation.py
NUM_EXEMPLARS = 5
K_RANGE = list(range(1, 9))              # K = 1..8
FALLBACK_K = 2                           # used only if no elbow is detected
DISCOVERY_METHOD = "kmeans_pp"

# Dataset (author decision: NewHomonym100 without bat_baseball, applied everywhere)
EXCLUDE_CLASSES = ["bat_baseball"]

ENV_PATHS = {
    "data_root": "SUNO_DATA_ROOT",
    "cifar_root": "SUNO_CIFAR_ROOT",
    "output_root": "SUNO_OUTPUT_ROOT",
    "exemplar_root": "SUNO_EXEMPLAR_ROOT",
}
FALLBACK_PATHS = {
    "data_root": "data/NewHomonym100",
    "cifar_root": "data/cifar100",
    "output_root": "outputs",
    "exemplar_root": "data/forget_exemplars",
}

# ============================================================
# DEFAULT CONFIG (nested dict; section keys match the keyword names of the package functions)
# ============================================================

DEFAULTS = {
    "paths": {k: None for k in ENV_PATHS},
    "data": {
        "exclude_classes": list(EXCLUDE_CLASSES),
        "image_size": IMAGE_SIZE,
        "mean": list(NORM_MEAN),
        "std": list(NORM_STD),
    },
    "model": {                            # -> suno.model.configure_model(**cfg["model"])
        "backbone": BACKBONE,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": list(LORA_TARGET_MODULES),
        "vision_blocks": None,            # None = all blocks (original); "early" | "late" | [block ids]
        "vision_target_modules": None,    # None = target_modules (original); else vision-tower LoRA modules only
    },
    "stage1": {                           # -> suno.stage1.train_stage1 / get_stage1
        "epochs": STAGE1_EPOCHS,
        "lr": STAGE1_LR,
        "batch": STAGE1_BATCH,
    },
    "stage1_merge": {                     # -> suno.stage1.train_stage1_merge (synthetic homonyms)
        "epochs": STAGE1_EPOCHS,
        "lr": STAGE1_LR,
        "batch": STAGE1_BATCH,
        "lambda_m": STAGE1_LAMBDA_M,
    },
    "suno": {                             # -> suno.unlearn.run_suno(**cfg["suno"])
        "epochs": SUNO_EPOCHS,
        "lr": SUNO_LR,
        "batch": SUNO_BATCH,
        "lambda_f": LAMBDA_F,
        "lambda_t": LAMBDA_T,
        "lambda_g": LAMBDA_G,
        "grad_clip": SUNO_GRAD_CLIP,
    },
    "discovery": {                        # -> suno.discovery.suno_discover_forget_set(**cfg["discovery"])
        "method": DISCOVERY_METHOD,
        "num_exemplars": NUM_EXEMPLARS,
        "k_range": list(K_RANGE),
        "fallback_k": FALLBACK_K,
        "k": None,                        # None = elbow; an int forces K (over-estimated-K ablation)
        "rule": "single",                 # "single" (Eq. 5) | "gap" (App. D)
        "k_max": None,                    # optional cap on the number of forget clusters (gap rule)
        "normalize_centroids": False,     # True = k_overestimation.py convention
    },
    # Baselines (author decision: Appendix B as written; implemented in baselines/, not here)
    "baselines": {
        "ga":       {"epochs": 2, "lr": 1e-4, "batch": 16},
        "graddiff": {"epochs": 5, "lr": 5e-4, "batch": 16, "coeff": 0.5},
        "kl":       {"epochs": 5, "lr": 5e-4, "batch": 16, "coeff": 1.0},
        "emmn":     {"epochs": 5, "lr": 5e-4, "batch": 16, "coeff": 1.0, "noise_std": 0.05},
        "fisher":   {"epochs": 5, "lr": 1e-6, "batch": 16, "l1": 1e-7},
        "cliperase": {"epochs": 15, "lr": 5e-5, "batch": 16, "temp": 0.07,
                      "l_rm": 1.0, "l_fm": 1.0, "l_cm": 0.1},
    },
    "seeds": [0],
    "smoke": False,
}


# ============================================================
# LOADING
# ============================================================

def deep_merge(base, override):
    """Recursively merge ``override`` into a copy of ``base`` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(s):
    if yaml is not None:
        return yaml.safe_load(s)
    try:
        return json.loads(s)
    except ValueError:
        return s


def parse_overrides(items):
    """['suno.epochs=1', 'seeds=[0,1,2]'] -> nested dict. Values are parsed as YAML (or JSON)."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override '{item}' is not of the form key.sub=value")
        key, val = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return out


def _read_file(path):
    with open(path) as f:
        text = f.read()
    if path.endswith(".json"):
        return json.loads(text) or {}
    if yaml is None:
        raise ImportError("PyYAML is required to read YAML configs (pip install pyyaml)")
    return yaml.safe_load(text) or {}


def resolve_paths(paths):
    """Fill unset paths from env vars / fallbacks and expand $VARS and ~."""
    out = {}
    for key, env in ENV_PATHS.items():
        v = os.environ.get(env) or paths.get(key) or FALLBACK_PATHS[key]
        out[key] = os.path.expanduser(os.path.expandvars(str(v)))
    for key, v in paths.items():                     # keep any extra user-defined paths
        if key not in out and v is not None:
            out[key] = os.path.expanduser(os.path.expandvars(str(v)))
    return out


def load_config(path=None, overrides=None):
    """Return the merged config dict: DEFAULTS <- YAML/JSON file <- env-var paths <- overrides.

    ``path`` may be None (defaults only). ``overrides`` is a nested dict or a list of
    'a.b=value' strings. A YAML file may contain ``base: other.yaml`` (relative to the file),
    which is loaded first and then overridden by the file itself.
    """
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        file_cfg = _read_file(path)
        base = file_cfg.pop("base", None)
        if base is not None:
            base_path = base if os.path.isabs(base) else os.path.join(os.path.dirname(path), base)
            cfg = deep_merge(cfg, load_config(base_path))
        cfg = deep_merge(cfg, file_cfg)
    ov = parse_overrides(overrides) if isinstance(overrides, (list, tuple)) else (overrides or {})
    paths_from_overrides = ov.get("paths", {}) if isinstance(ov.get("paths"), dict) else {}
    cfg["paths"] = resolve_paths(cfg.get("paths") or {})
    cfg = deep_merge(cfg, ov)
    for k, v in paths_from_overrides.items():        # explicit overrides beat env vars
        cfg["paths"][k] = os.path.expanduser(os.path.expandvars(str(v)))
    return cfg


def save_config(cfg, path):
    """Write the resolved config next to the results (YAML if available, else JSON)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        if yaml is not None and not path.endswith(".json"):
            yaml.safe_dump(cfg, f, sort_keys=False)
        else:
            json.dump(cfg, f, indent=2)


# ============================================================
# PATH HELPERS
# ============================================================

def train_root(cfg):
    return os.path.join(cfg["paths"]["data_root"], "train")


def test_root(cfg):
    return os.path.join(cfg["paths"]["data_root"], "test")


def exemplar_dir(cfg, sense=None):
    """'<exemplar_root>/{sense}' template (sense=None) or the folder of one sense."""
    tpl = os.path.join(cfg["paths"]["exemplar_root"], "{sense}")
    return tpl if sense is None else tpl.format(sense=sense)


def output_dir(cfg, *parts, create=True):
    d = os.path.join(cfg["paths"]["output_root"], *parts)
    if create:
        os.makedirs(d, exist_ok=True)
    return d

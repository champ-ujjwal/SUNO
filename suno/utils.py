"""
Small shared utilities (seeding, logging, data loaders, smoke mode).

SMOKE mode (from mia_evaluation.py --smoke): when the module-level flag ``SMOKE`` is True, every
training loop wrapped in :func:`limited` stops after 2 steps, SUNO runs a single epoch, data loaders
use no worker processes and Stage-1 checkpoints are neither read from nor written to the cache.
Callers should also pass tiny index subsets. Set it with :func:`set_smoke` (never import the
name ``SMOKE`` directly: read ``suno.utils.SMOKE`` so that later changes are seen).
"""

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SMOKE = False          # set by set_smoke(True): tiny subsets / 2 steps everywhere
NUM_WORKERS = 8        # DataLoader workers outside smoke mode (mia_evaluation.py value)


def set_smoke(flag=True):
    """Turn smoke mode on/off for the whole package."""
    global SMOKE
    SMOKE = bool(flag)


def is_smoke():
    return SMOKE


def set_num_workers(n):
    global NUM_WORKERS
    NUM_WORKERS = int(n)


# from mia_evaluation.py:set_seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# from mia_evaluation.py:Logger
class Logger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def __call__(self, msg=""):
        print(msg, flush=True)
        with open(self.path, "a") as f:
            f.write(msg + "\n")


# from mia_evaluation.py:loader
def loader(ds, idx, batch, shuffle, seed=0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(ds, list(idx)), batch_size=batch, shuffle=shuffle,
                      num_workers=0 if SMOKE else NUM_WORKERS, pin_memory=DEVICE == "cuda",
                      generator=g if shuffle else None)


# from mia_evaluation.py:cycle
def cycle(dl):
    while True:
        for b in dl:
            yield b


# from mia_evaluation.py:limited
def limited(it, n):
    """Cap the number of steps in --smoke mode."""
    for i, b in enumerate(it):
        if SMOKE and i >= 2:
            return
        if n is not None and i >= n:
            return
        yield b


def setup(cfg):
    """Apply the runtime parts of a config: smoke flag and backbone/LoRA settings."""
    from . import model as _model
    set_smoke(cfg.get("smoke", False))
    _model.configure_model(**cfg.get("model", {}))

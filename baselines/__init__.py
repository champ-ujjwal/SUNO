"""
Standard unlearning baselines of paper Appendix B.2 (GA, GradDiff, KL Minimization, EMMN, Fisher).

New implementations of App. B.2 as written (author decision), on the shared suno.* helpers:
vision LoRA only (text frozen), AdamW, start from the shared Stage-1 model, batch 16;
forgetting objective = negative CLIP loss over the coarse-prompt gallery (see baselines.common).

    from baselines import run_baseline
    run_baseline("graddiff", model, train_ds, forget_idx, retain_idx, cfg, seed)

CLIPErase lives in the separate package ``cliperase`` (cliperase.run.run_cliperase).
"""

from .common import (DISPLAY, METHODS, forget_objective, make_optimizer, resolve_hparams,  # noqa: F401
                     run_baseline, unlearn_loop)
from .emmn import run_emmn  # noqa: F401
from .fisher import run_fisher  # noqa: F401
from .ga import run_ga  # noqa: F401
from .graddiff import run_graddiff  # noqa: F401
from .kl import run_kl  # noqa: F401

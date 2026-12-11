"""
Fisher Forgetting, App. B.2: forgetting objective + sparsity (L1) term on the trainable LoRA parameters.

    L = L_forget(D_f) + l1 * sum_p mean(|p|)        p = trainable (vision) LoRA tensors, l1 = 1e-7

The L1 term is the one of the existing code (mia_evaluation.py:run_forget_only_baseline, 'fisher'); it is
a parameter term, so no retain data is loaded. AdamW lr 1e-6, 5 epochs, batch 16.
"""

from .common import resolve_hparams, unlearn_loop


# regulariser expression from mia_evaluation.py:run_forget_only_baseline (method == "fisher")
def fisher_regularizer(ctx, retain_batch=None):
    return ctx.hp["l1"] * sum(p.abs().mean() for p in ctx.params)


# new: App. B.2 Fisher
def run_fisher(model, ds, forget_idx, retain_idx=None, cfg=None, seed=0):
    hp = resolve_hparams("fisher", cfg)
    return unlearn_loop(model, ds, forget_idx, retain_idx if retain_idx is not None else [], seed, hp,
                        regularizer=fisher_regularizer)

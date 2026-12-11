"""
Evaluation code of SUNO.

Modules
    evaluation.features     per-sample zero-shot signals (attack_features), AUC with bootstrap CI
    evaluation.accuracy     A_f / A_t / A_g on Homonym18K (coarse zero-shot over the prompt gallery) and
                            CIFAR-100 forget / retain accuracy
    evaluation.retrieval    paraphrase text-to-image retrieval (Tables 5-6): AP, F-mAP, P@10/P@50
    evaluation.dedup        exact / near-duplicate removal for membership inference (clean pools)
    evaluation.mia_lira     offline (primary) and online LiRA with shared shadow models, sense-stratified AUC

Only constants are defined here, so ``import evaluation`` does not need torch.
"""

METHOD_DISPLAY = {
    "pretrained": "Pre-trained CLIP",
    "original": "Original (before unlearning)", "retrain": "Retrain (gold standard)",
    "ga": "GA", "graddiff": "GradDiff", "kl": "KL Minimization", "fisher": "Fisher",
    "emmn": "EMMN", "cliperase": "CLIPErase", "suno_p": "SUNO-P", "suno": "SUNO",
}

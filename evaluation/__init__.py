"""
Evaluation code of the SUNO reproducibility package (logic copied from the original evaluation scripts).

Modules
    evaluation.features     per-sample zero-shot signals (attack_features), AUC helpers with bootstrap CI
    evaluation.accuracy     A_f / A_t / A_g on Homonym18K (coarse zero-shot over the prompt gallery) and
                            CIFAR-100 forget / retain accuracy
    evaluation.retrieval    paraphrase text-to-image retrieval (Tables 5-6): AP, F-mAP, P@10/P@50
    evaluation.dedup        exact / near-duplicate removal for membership inference (clean pools)
    evaluation.mia_lira     offline (primary) and online LiRA with shared shadow models, sense-stratified AUC
    evaluation.mia_learned  learned logistic-regression attack on apple (evaluation.mode mia_learned,
                            scripts/apple_mia_learned.py)

Only constants are defined here, so ``import evaluation`` does not need torch.
"""

# from mia_evaluation.py:DIRECTIONS  (key -> (forget sense, target-retain sense))
APPLE_HOMONYM = "apple"
APPLE_DIRECTIONS = {
    "fruit": ("apple_fruit", "apple_company"),
    "company": ("apple_company", "apple_fruit"),
}

# from mia_evaluation.py:ALL_METHODS / DISPLAY (+ retrieval_eval.py "pretrained")
ALL_METHODS = ["original", "retrain", "ga", "graddiff", "kl", "fisher", "emmn",
               "cliperase", "suno_p", "suno"]
METHOD_DISPLAY = {
    "pretrained": "Pre-trained CLIP",
    "original": "Original (before unlearning)", "retrain": "Retrain (gold standard)",
    "ga": "GA", "graddiff": "GradDiff", "kl": "KL Minimization", "fisher": "Fisher",
    "emmn": "EMMN", "cliperase": "CLIPErase", "suno_p": "SUNO-P", "suno": "SUNO",
}

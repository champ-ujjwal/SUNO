"""
Numbers printed in the paper, for side-by-side comparison in the results files (standard library only).

Transcribed from the paper text (Tables 1-4, 6, C2 and D3). Values are accuracies in [0, 1]. They are written
next to the reproduced numbers in results.json; they are never used by any computation.
"""

# Table 1: Homonym18K, averaged over all homonyms (A_vf, A_vt, A_vg)
TABLE1 = {
    "ga": (0.002, 0.040, 0.071), "graddiff": (0.030, 0.445, 0.744), "kl": (0.025, 0.442, 0.753),
    "fisher": (0.504, 0.730, 0.753), "emmn": (0.027, 0.443, 0.744), "cliperase": (0.000, 0.763, 0.932),
    "suno_p": (0.000, 0.933, 0.938), "suno": (0.000, 0.932, 0.938),
}

# Table 2: CIFAR-100 class-level unlearning (A_vf, A_vg), averaged over all 100 forget classes.
# Single-sense task: there is no target-retain set, so SUNO and SUNO-P coincide.
TABLE2 = {
    "ga": (0.000, 0.010), "graddiff": (0.000, 0.664), "kl": (0.000, 0.666), "fisher": (0.207, 0.814),
    "emmn": (0.197, 0.830), "cliperase": (0.000, 0.821), "suno_p": (0.000, 0.835), "suno": (0.000, 0.835),
}

# Table 3: synthetic 'reptile' (forget snake): snake, crocodile, dinosaur, lizard, turtle, Acc (95 classes)
TABLE3_COLUMNS = ["snake", "crocodile", "dinosaur", "lizard", "turtle", "A_g"]
TABLE3 = {
    "ga": (0.00, 0.02, 0.01, 0.00, 0.04, 0.03), "graddiff": (0.01, 0.08, 0.11, 0.06, 0.09, 0.40),
    "kl": (0.00, 0.05, 0.07, 0.04, 0.06, 0.39), "fisher": (0.02, 0.12, 0.18, 0.10, 0.15, 0.44),
    "emmn": (0.01, 0.09, 0.14, 0.08, 0.12, 0.42), "cliperase": (0.00, 0.27, 0.61, 0.21, 0.35, 0.75),
    "suno_p": (0.06, 0.41, 0.71, 0.67, 0.66, 0.76), "suno": (0.05, 0.39, 0.74, 0.65, 0.68, 0.74),
}

# Table 4: bat, (A_f, A_t, A_g) forgetting bat_animal | forgetting bat_sport (= bat_cricket)
TABLE4 = {
    "ga": ((0.000, 0.000, 0.071), (0.000, 0.000, 0.071)),
    "graddiff": ((0.050, 0.051, 0.687), (0.005, 0.733, 0.748)),
    "kl": ((0.041, 0.117, 0.709), (0.000, 0.710, 0.756)),
    "fisher": ((0.530, 0.950, 0.750), (0.950, 0.560, 0.740)),
    "emmn": ((0.050, 0.042, 0.678), (0.008, 0.750, 0.751)),
    "cliperase": ((0.000, 0.327, 0.925), (0.000, 0.716, 0.932)),
    "suno_p": ((0.000, 0.899, 0.941), (0.000, 0.933, 0.938)),
    "suno": ((0.000, 0.924, 0.941), (0.000, 0.933, 0.938)),
}
TABLE4_SENSES = ("bat_animal", "bat_cricket")

# Table D3 (App. D): bat with a ResNet-50 visual encoder, same layout as TABLE4
TABLED3 = {
    "ga": ((0.000, 0.000, 0.072), (0.000, 0.000, 0.072)),
    "graddiff": ((0.010, 0.030, 0.559), (0.010, 0.000, 0.532)),
    "kl": ((0.000, 0.364, 0.814), (0.061, 0.070, 0.832)),
    "fisher": ((0.360, 0.859, 0.917), (0.535, 0.750, 0.919)),
    "emmn": ((0.010, 0.030, 0.544), (0.010, 0.000, 0.539)),
    "cliperase": ((0.000, 0.859, 0.907), (0.000, 0.690, 0.922)),
    "suno_p": ((0.040, 0.939, 0.935), (0.121, 0.920, 0.935)),
    "suno": ((0.010, 0.929, 0.935), (0.141, 0.930, 0.933)),
}

# Table 6: paraphrase retrieval on apple, forget apple_fruit, mean over three seeds
# (A_f, F-mAP Q_w, F-mAP Q_w/o, F-mAP all queries, A_t)
TABLE6 = {
    "ga": (0.000, 0.044, 0.060, 0.053, 0.000), "graddiff": (0.017, 0.285, 0.832, 0.577, 0.789),
    "kl": (0.003, 0.307, 0.870, 0.607, 0.805), "fisher": (0.501, 0.450, 0.850, 0.663, 0.741),
    "emmn": (0.016, 0.285, 0.831, 0.576, 0.788), "cliperase": (0.000, 0.017, 0.045, 0.032, 0.908),
    "suno_p": (0.000, 0.017, 0.034, 0.026, 0.950), "suno": (0.000, 0.017, 0.029, 0.023, 0.954),
}

# Table C2: ElephantAndWhale (SUNO). Rows whale / elephant / Acc (98 classes);
# columns pre-trained CLIP, fine-tuned (Stage 1), SUNO forget whale, SUNO forget elephant.
TABLEC2 = {
    "whale": (0.19, 0.53, 0.00, 0.53),
    "elephant": (0.49, 0.71, 0.72, 0.00),
    "A_g": (0.60, 0.76, 0.73, 0.74),
}

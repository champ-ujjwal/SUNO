Synthetic homonym 'ElephantAndWhale' = elephant + whale on CIFAR-100; Stage 1 = merge objective, 1 epoch(s), lambda_m 40; seeds [0]. Zero-shot accuracy (fraction).

| ElephantAndWhale | Pre-trained CLIP | Fine-tuned (Stage 1) | SUNO forget elephant | SUNO forget whale |
|---|---|---|---|---|
| elephant | 0.65 | 0.67 | 0.02 | 0.69 |
| whale | 0.06 | 0.49 | 0.48 | 0.05 |
| Acc (98 classes) | 0.57 | 0.72 | 0.72 | 0.71 |

- SUNO forget elephant (seed 0): K = 3, |D_f| = 421, purity 100.0%
- SUNO forget whale (seed 0): K = 3, |D_f| = 312, purity 100.0%

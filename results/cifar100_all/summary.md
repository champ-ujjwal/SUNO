CIFAR-100 class unlearning, every class forgotten once (100 forget classes); Stage 1 = 4 epochs; seed 0; zero-shot prediction (100-way). Accuracies in %; mean, variance (%², population variance) and std over the forget classes. A_f on the forget class's test images, A_r on the other 99 classes'.

| Method | runs | mean A_f ↓ | var A_f | std A_f | mean A_r ↑ | var A_r | std A_r |
|---|---|---|---|---|---|---|---|
| Original (Stage 1, 4 ep) | 100 | 83.75 | 93.83 | 9.69 | 83.75 | 0.01 | 0.10 |
| GA | 100 | 0.00 | 0.00 | 0.00 | 1.01 | 0.00 | 0.00 |
| GradDiff | 100 | 0.00 | 0.00 | 0.00 | 66.40 | 64.81 | 8.05 |
| KL Minimization | 100 | 0.00 | 0.00 | 0.00 | 66.61 | 67.17 | 8.20 |
| EMMN | 100 | 19.71 | 499.43 | 22.35 | 82.96 | 0.09 | 0.30 |
| CLIPErase | 100 | 0.00 | 0.00 | 0.00 | 82.07 | 0.17 | 0.41 |
| Fisher (SUNO def.) | 100 | 20.70 | 356.13 | 18.87 | 81.42 | 1.49 | 1.22 |
| SUNO-P | 100 | 0.02 | 0.02 | 0.14 | 83.46 | 0.03 | 0.17 |

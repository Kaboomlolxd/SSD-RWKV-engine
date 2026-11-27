# Does the gradient agree with changing the weights?

This exploratory implementation check was specified [before running the finite differences](gradient_check_design.json), after the main masks had been selected. It uses only the eight calibration snippets. The same loss and the same BF16-rounded g32 error direction are evaluated twice: once from the archived backward pass and once from actual forward evaluations with positive and negative weight perturbations. The latter uses no autograd and accumulates the vocabulary normalization in FP64.

At each checkpoint we perturb all normalization parameters together, then the disjoint set of all other eligible vectors together. For each group, the predicted derivative is the sum of its archived derivatives per snippet. The measured central difference divides the loss difference at +h and −h by 2h. One full step is the entire quantization error for that group. Relative L2 error is the norm of the eight discrepancies divided by the norm of the eight predicted derivatives.

| Model | Group | Relative L2, h=1/2 | Relative L2, h=1/8 | Sign matches at h=1/8 |
| --- | --- | ---: | ---: | ---: |
| 0.1B | Normalization | 28.14% | 2.56% | 8/8 |
| 0.1B | Other eligible vectors | 0.232% | 0.112% | 8/8 |
| 2.9B | Normalization | 21.10% | 1.98% | 8/8 |
| 2.9B | Other eligible vectors | 0.057% | 0.125% | 8/8 |

All 32 signs also match at h=1/2. Unperturbed mean losses per snippet agree with the archived calibration forward to within 0.00000044 nats at both sizes. The larger normalization step is noticeably nonlinear, particularly at 0.1B. This supports using the gradient as a *local* scoring rule rather than estimating deployed loss from the sum of scores. An aggregate directional check cannot validate every individual tensor rank, and these are neither independent test data nor native runtime comparisons.

Raw per-snippet predictions, plus/minus forward losses and differences: [0.1B](small_gradient_check.json), [2.9B](large_gradient_check.json). On a fresh copy with the same model assets, run `experiments/check_allocation_gradients.py small` or `large` using the study's Python environment.

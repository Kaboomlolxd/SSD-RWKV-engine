# Why the equal-budget control is informative

This exploratory diagnostic compares the source BF16 vectors in the normalization and control packs with those same vectors decoded from the uniform g32 pack. It was added **after** protocol freeze and while native scoring was in progress; it is not a primary outcome. The compared sets have the same element count within each checkpoint. Unselected tensor payloads are identical between policies under the [matched-budget protocol](../2026-11-24-matched-budget/protocol.json).

| Checkpoint | BF16 elements in each allocation | Squared error removed, norm | Squared error removed, control | Root mean squared error, norm / control |
| --- | ---: | ---: | ---: | ---: |
| 0.1B | 58,368 | 0.350178 | 0.397552 | 0.002449 / 0.002610 |
| 2.9B | 501,760 | 1.297344 | 2.577846 | 0.001608 / 0.002267 |

Preserving either set eliminates its codec reconstruction error exactly in the stored BF16 representation. The non-normalization allocation removes **more** absolute squared error on both models. An unweighted squared-error criterion would therefore select the non-normalization allocation if restricted to these two choices. This is a comparison of parameter coordinates in their stored units. It does not measure the effect on activations, recurrent state, task accuracy or next-token probability. In particular, it is not a comparison with a sensitivity-calibrated allocation.

The [per-tensor results](weight_error.json) include the exact bytes' SHA-256 identities. From the repository root, with the original identified packs, run:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/budget_weight_error.py --out tmp/weight-error-new.json
```

The script does not load a checkpoint into memory or run inference. It checks manifest identities, reads paired records by name, decodes the FP32 min/max and U8 values in groups of 32, and accumulates squared differences in FP64. It measures source-format reconstruction before any native parameter conversion.

# Native predictions: 0.1B

Twelve windows, 48 targets each; context 256. The two allocation packs have identical aligned file and record lengths. Loss and KL are nats per target. KL is from the resident FP16 next-token distribution to the candidate.

| Policy | Observed-token NLL | KL | Top-one matches with FP16 / 576 | Mean terminal relative L2 |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 2.829916 | 0.000000 | 576 | 0.000000 |
| uniform | 2.851413 | 0.031404 | 510 | 0.085921 |
| control | 2.849349 | 0.030988 | 509 | 0.085200 |
| norm | 2.830539 | 0.001436 | 556 | 0.019148 |
| calibrated | 2.828669 | 0.001236 | 556 | 0.016971 |

| Calibration minus normalization | Mean | Paired conditional 95% interval |
| --- | ---: | ---: |
| NLL (primary) | -0.001869 | [-0.005643, +0.000594] |
| KL | -0.000200 | [-0.000289, -0.000118] |
| Top-one agreement, fraction | +0.000000 | [-0.003472, +0.003472] |
| Terminal state relative L2 | -0.002178 | [-0.002662, -0.001721] |

| Evaluation file | Within-file NLL difference | NLL difference with file omitted |
| --- | ---: | ---: |
| emma | +0.001513 | -0.002997 |
| moby | -0.009221 | +0.000581 |
| http | -0.000983 | -0.002165 |
| python | +0.001214 | -0.002897 |

Lower NLL, KL or state error favors calibration; higher top-one agreement favors calibration. Only observed-token NLL is primary. Omitting a source is a descriptive sensitivity check. All estimates are conditional on the selected windows; an interval crossing zero does not establish equivalence.

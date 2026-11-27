# Native predictions: 2.9B

Twelve windows, 48 targets each; context 256. The two allocation packs have identical aligned file and record lengths. Loss and KL are nats per target. KL is from the resident FP16 next-token distribution to the candidate.

| Policy | Observed-token NLL | KL | Top-one matches with FP16 / 576 | Mean terminal relative L2 |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 2.059774 | 0.000000 | 576 | 0.000000 |
| uniform | 2.064316 | 0.042018 | 536 | 0.092168 |
| control | 2.065191 | 0.042198 | 536 | 0.090733 |
| norm | 2.057156 | 0.002188 | 568 | 0.027168 |
| calibrated | 2.057985 | 0.002144 | 568 | 0.017122 |

| Calibration minus normalization | Mean | Paired conditional 95% interval |
| --- | ---: | ---: |
| NLL (primary) | +0.000828 | [+0.000170, +0.001528] |
| KL | -0.000044 | [-0.000060, -0.000029] |
| Top-one agreement, fraction | +0.000000 | [+0.000000, +0.000000] |
| Terminal state relative L2 | -0.010046 | [-0.010724, -0.009306] |

| Evaluation file | Within-file NLL difference | NLL difference with file omitted |
| --- | ---: | ---: |
| emma | +0.000128 | +0.001062 |
| moby | +0.001703 | +0.000537 |
| http | +0.001410 | +0.000635 |
| python | +0.000073 | +0.001080 |

Lower NLL, KL or state error favors calibration; higher top-one agreement favors calibration. Only observed-token NLL is primary. Omitting a source is a descriptive sensitivity check. All estimates are conditional on the selected windows; an interval crossing zero does not establish equivalence.

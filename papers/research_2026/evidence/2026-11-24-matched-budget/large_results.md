# Equal-budget result: 2.9B RWKV-7

All four policies and both context lengths are complete for this checkpoint. There are 12 paired windows from four fixed files and 576 distinct target positions. Intervals resample windows within those files. Negative NLL differences favor preserving normalization.

**Primary, context 256: -0.008034 [-0.025098, +0.010208] nats per target** (normalization minus one fixed width-matched control allocation; conditional 95% interval).

Aligned weight file: 3,688,271,880 bytes for each allocation; 3,685,464,848 record bytes. JSON metadata is separate.

| Norm minus control | 32-token context | 256-token context | Paired difference (256 minus 32) |
| --- | ---: | ---: | ---: |
| NLL, nats/target | -0.052271 [-0.075501, -0.032112] | -0.008034 [-0.025098, +0.010208] | +0.044237 [+0.021466, +0.067197] |
| KL(FP16 to candidate), nats | -0.041572 [-0.048415, -0.035053] | -0.040010 [-0.051780, -0.030336] | +0.001562 [-0.011625, +0.013978] |
| Top-1 agreement, fraction | +0.076389 [+0.067708, +0.085069] | +0.055556 [+0.043403, +0.067708] | -0.020833 [-0.038194, -0.005208] |
| Terminal relative L2 | -0.071439 [-0.084691, -0.059066] | -0.063565 [-0.068864, -0.057542] | +0.007874 [-0.002413, +0.019233] |

| Policy | Context | Mean NLL | Mean KL from FP16 | Top-1 agreement | Mean terminal relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 32 | 2.443735 | 0.000000 | 1.000000 | 0.000000 |
| uniform | 32 | 2.491917 | 0.042924 | 0.907986 | 0.092291 |
| control | 32 | 2.492339 | 0.043101 | 0.907986 | 0.091749 |
| norm | 32 | 2.440068 | 0.001529 | 0.984375 | 0.020310 |
| fp16 | 256 | 2.059774 | 0.000000 | 1.000000 | 0.000000 |
| uniform | 256 | 2.064316 | 0.042018 | 0.930556 | 0.092168 |
| control | 256 | 2.065191 | 0.042198 | 0.930556 | 0.090733 |
| norm | 256 | 2.057156 | 0.002188 | 0.986111 | 0.027168 |

| Source | Window | NLL difference, 32 | NLL difference, 256 |
| --- | --- | ---: | ---: |
| emma | emma_0 | -0.071997 | -0.031814 |
| emma | emma_1 | -0.011874 | +0.009424 |
| emma | emma_2 | -0.019623 | -0.054799 |
| moby | moby_0 | -0.047098 | -0.024316 |
| moby | moby_1 | +0.008116 | +0.052506 |
| moby | moby_2 | -0.022434 | -0.037570 |
| http | http_0 | -0.023748 | +0.056410 |
| http | http_1 | -0.053544 | -0.038343 |
| http | http_2 | -0.182738 | -0.006912 |
| python | python_0 | -0.088865 | +0.000912 |
| python | python_1 | -0.061645 | -0.028015 |
| python | python_2 | -0.051803 | +0.006103 |

### Exploratory sensitivity of the primary contrast

7/12 windows favor normalization. Exhaustively enumerating the 531,441 equally likely ordered within-source resamples yields a percentile interval of [-0.025230, +0.010589]. This checks Monte Carlo sensitivity; it uses the same data, not an independent sample.

| Source | Within-source mean | Mean after omitting this source |
| --- | ---: | ---: |
| emma | -0.025730 | -0.002136 |
| moby | -0.003127 | -0.009670 |
| http | +0.003718 | -0.011952 |
| python | -0.007000 | -0.008379 |

These are diagnostic comparisons. They do not supply an equivalence margin, certify the packs, or evaluate predictions on an application task.

Protocol SHA-256: `cd36f86d8c0900bc11463bab973c7cda54c56ece18f0545d6e70b3dc0801deee`.

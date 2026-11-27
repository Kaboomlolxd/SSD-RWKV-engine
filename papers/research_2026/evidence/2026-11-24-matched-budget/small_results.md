# Equal-budget result: 0.1B RWKV-7

All four policies and both context lengths are complete for this checkpoint. There are 12 paired windows from four fixed files and 576 distinct target positions. Intervals resample windows within those files. Negative NLL differences favor preserving normalization.

**Primary, context 256: -0.018811 [-0.037922, -0.002962] nats per target** (normalization minus one fixed width-matched control allocation; conditional 95% interval).

Aligned weight file: 240,226,312 bytes for each allocation; 238,902,064 record bytes. JSON metadata is separate.

| Norm minus control | 32-token context | 256-token context | Paired difference (256 minus 32) |
| --- | ---: | ---: | ---: |
| NLL, nats/target | -0.016259 [-0.034650, -0.000798] | -0.018811 [-0.037922, -0.002962] | -0.002551 [-0.009914, +0.005517] |
| KL(FP16 to candidate), nats | -0.035630 [-0.042595, -0.028744] | -0.029552 [-0.035036, -0.023905] | +0.006078 [-0.000621, +0.013814] |
| Top-1 agreement, fraction | +0.072917 [+0.053819, +0.092014] | +0.081597 [+0.057292, +0.109375] | +0.008681 [-0.013889, +0.031250] |
| Terminal relative L2 | -0.067474 [-0.090573, -0.047740] | -0.066051 [-0.089366, -0.047550] | +0.001423 [-0.001452, +0.003624] |

| Policy | Context | Mean NLL | Mean KL from FP16 | Top-1 agreement | Mean terminal relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 32 | 3.266753 | 0.000000 | 1.000000 | 0.000000 |
| uniform | 32 | 3.276380 | 0.037878 | 0.894097 | 0.086704 |
| control | 32 | 3.276035 | 0.037442 | 0.895833 | 0.086050 |
| norm | 32 | 3.259776 | 0.001812 | 0.968750 | 0.018576 |
| fp16 | 256 | 2.829916 | 0.000000 | 1.000000 | 0.000000 |
| uniform | 256 | 2.851413 | 0.031404 | 0.885417 | 0.085921 |
| control | 256 | 2.849349 | 0.030988 | 0.883681 | 0.085200 |
| norm | 256 | 2.830539 | 0.001436 | 0.965278 | 0.019148 |

| Source | Window | NLL difference, 32 | NLL difference, 256 |
| --- | --- | ---: | ---: |
| emma | emma_0 | -0.024464 | -0.015392 |
| emma | emma_1 | -0.021975 | +0.008045 |
| emma | emma_2 | -0.071341 | -0.038159 |
| moby | moby_0 | -0.089855 | -0.089156 |
| moby | moby_1 | +0.016478 | +0.026631 |
| moby | moby_2 | +0.016267 | +0.032697 |
| http | http_0 | -0.017868 | -0.026584 |
| http | http_1 | -0.035583 | -0.006231 |
| http | http_2 | +0.012390 | -0.012987 |
| python | python_0 | -0.009679 | -0.056096 |
| python | python_1 | +0.011247 | -0.039201 |
| python | python_2 | +0.019272 | -0.009297 |

### Exploratory sensitivity of the primary contrast

9/12 windows favor normalization. Exhaustively enumerating the 531,441 equally likely ordered within-source resamples yields a percentile interval of [-0.037544, -0.003110]. This checks Monte Carlo sensitivity; it uses the same data, not an independent sample.

| Source | Within-source mean | Mean after omitting this source |
| --- | ---: | ---: |
| emma | -0.015169 | -0.020025 |
| moby | -0.009943 | -0.021767 |
| http | -0.015267 | -0.019992 |
| python | -0.034865 | -0.013460 |

These are diagnostic comparisons. They do not supply an equivalence margin, certify the packs, or evaluate predictions on an application task.

Protocol SHA-256: `cd36f86d8c0900bc11463bab973c7cda54c56ece18f0545d6e70b3dc0801deee`.

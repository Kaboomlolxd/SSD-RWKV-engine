# What calibration selected

This records the selected masks **before interpreting their evaluation scores**. It does not rank the accuracy of the two policies.

| Checkpoint | Eligible | BF16 slots | Selected normalization | Selected recurrent | Sum of record bytes | Aligned weight-file bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1B | 220 | 76 | 51 | 25 | 238,902,064 | 240,226,312 |
| 2.9B | 580 | 196 | 123 | 73 | 3,685,464,848 | 3,688,271,880 |

All 12 (0.1B) and all 32 (2.9B) attention normalization **biases and scales** are selected. The full allocation pattern is in the [figure](../../figures/calibrated_allocation.pdf), and the [small](small_selection.json) and [large](large_selection.json) records contain every eligible vector's per-snippet derivatives, scores and selected names.

The remaining slots concentrate on key controls, but the learned rules differ by checkpoint. Of 25 non-normalization selections at 0.1B, ten are `att.k_a` and four are `att.k_k`. At 2.9B those counts are 27 and 24 of 73. These are selections made by a first-order proxy on eight specified snippets, not proof that any single tensor causes an end-to-end improvement.

As an exploratory stability check, omit one of the four calibration files and rerank the previously computed per-snippet derivatives. At 0.1B, 70–74 of the original 76 slots remain selected; at 2.9B, 174–190 of 196 remain selected. These alternative masks were not scored. The archived masks used all eight snippets and were never changed based on evaluation outcomes.

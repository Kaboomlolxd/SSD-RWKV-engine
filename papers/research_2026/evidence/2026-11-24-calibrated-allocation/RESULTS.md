# Calibrated allocation: completed results

- **0.1B:** native NLL(calibrated minus norm) -0.001869 nats/target (95% conditional interval -0.005643 to +0.000594); KL change -0.000200. BLiMP accuracy difference +0.00 percentage points (+0.00 to +0.00); mean sentence preference margin change -0.0019 nats.
- **2.9B:** native NLL(calibrated minus norm) +0.000828 nats/target (95% conditional interval +0.000170 to +0.001528); KL change -0.000044. BLiMP accuracy difference +0.00 percentage points (+0.00 to +0.00); mean sentence preference margin change -0.0003 nats.

All comparisons are calibrated minus normalization. Negative NLL favors calibration; positive agreement accuracy or grammar margin favors calibration. The grammar result uses the decoded evaluator and a prespecified native spot check. Conditional intervals are not equivalence tests.

Native and decoded task probes agree on 32 of 32 preferences (maximum absolute margin difference 0.0347 nats).

Exploratory calibration stability: if one calibration file is omitted and the same gradients reranked, the numbers of selected vectors retained (out of 76 or 196) are 0.1B: {'austen-persuasion': 74, 'carroll-alice': 72, 'chesterton-brown': 70, 'bryant-stories': 74}; 2.9B: {'austen-persuasion': 187, 'carroll-alice': 174, 'chesterton-brown': 185, 'bryant-stories': 190}. These are selection-sensitivity counts, not new native model runs.

See [study design and reproduction](README.md), [small native analysis](small_native_analysis.json), [large native analysis](large_native_analysis.json), [small grammar analysis](small_task_analysis.json), and [large grammar analysis](large_task_analysis.json).

An exploratory restriction to the 240 pairs with equal token counts on both sides gives the following correct counts: 0.1B: {'source': 232, 'uniform': 229, 'norm': 232, 'calibrated': 232}; 2.9B: {'source': 230, 'uniform': 229, 'norm': 230, 'calibrated': 230}. The prespecified primary task scores use all 256 pairs.

[Cross-file sensitivity check](CROSSFIT.md) and independent task/probe reviews for [0.1B](small_task_and_probe_review.md) and [2.9B](large_task_and_probe_review.md) give the per-paradigm counts, native margins and finite-benchmark sensitivity.

# Agreement decisions on 2.9B

Counts from the four archived decoded-weight runs, 64 fixed pairs per row. The final columns count pairs correct only with calibration or only with normalization.

| Paradigm | Source | Uniform U8 | Normalization | Calibration | Cal. only | Norm only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plural subject–verb | 60 | 62 | 61 | 61 | 0 | 0 |
| Determiner–noun | 63 | 63 | 63 | 63 | 0 | 0 |
| Anaphor number | 62 | 62 | 62 | 62 | 0 | 0 |
| Distractor noun | 61 | 58 | 60 | 60 | 0 | 0 |

Paired preference disagreements: 0/256. The two allocations made the same grammatical choice on every sampled pair; a paired empirical bootstrap can only resample zero changes.

**Exploratory finite-benchmark bound:** with zero observed disagreements, the 95% upper bound is 45 of the 4,000 available pairs (1.12%). This bounds the possible absolute accuracy difference as well. It treats the frozen seeded selections as independent uniform samples without replacement, conditional on these four fixed 1,000-pair paradigms and this checkpoint. It says nothing about other paradigms or languages; no equivalence margin was specified.

To obtain the bound, for D total disagreeing pairs maximize the chance of missing all of them over their unknown allocation to the four paradigms. That probability is the product of C(1000−d,64)/C(1000,64) across paradigms, maximized by splitting D as evenly as possible because each next disagreement is progressively harder to miss within the same paradigm. The bound is the largest D for which this maximum is at least 0.05. It does not require the 4,000 sentences to be statistically independent.

## Native probe

The original evaluator and the decoded-weight evaluator each scored the first sampled pair per paradigm and policy. Positive margins favor the grammatical sentence. Native source uses the resident FP16 artifact; decoded source uses the original BF16 checkpoint in FP32 arithmetic.

| Paradigm | Policy | Row | Native margin (nats) | Decoded margin (nats) | Same decision |
| --- | --- | ---: | ---: | ---: | --- |
| Plural subject–verb | source | 5 | -0.17121 | -0.17336 | yes |
| Plural subject–verb | uniform | 5 | +0.78525 | +0.79382 | yes |
| Plural subject–verb | norm | 5 | -0.24094 | -0.22962 | yes |
| Plural subject–verb | calibrated | 5 | -0.24505 | -0.24250 | yes |
| Determiner–noun | source | 39 | +3.80957 | +3.80994 | yes |
| Determiner–noun | uniform | 39 | +4.02481 | +4.01649 | yes |
| Determiner–noun | norm | 39 | +3.77994 | +3.77267 | yes |
| Determiner–noun | calibrated | 39 | +3.77267 | +3.77008 | yes |
| Anaphor number | source | 31 | +3.76624 | +3.76454 | yes |
| Anaphor number | uniform | 31 | +2.90420 | +2.92618 | yes |
| Anaphor number | norm | 31 | +3.95063 | +3.93329 | yes |
| Anaphor number | calibrated | 31 | +3.95610 | +3.95411 | yes |
| Distractor noun | source | 19 | +0.05982 | +0.06498 | yes |
| Distractor noun | uniform | 19 | -0.08172 | -0.09802 | yes |
| Distractor noun | norm | 19 | -0.00385 | -0.01949 | yes |
| Distractor noun | calibrated | 19 | -0.00509 | -0.01876 | yes |

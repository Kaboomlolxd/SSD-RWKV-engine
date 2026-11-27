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

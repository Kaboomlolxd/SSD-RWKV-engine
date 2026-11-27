# Agreement decisions on 0.1B

Counts from the four archived decoded-weight runs, 64 fixed pairs per row. The final columns count pairs correct only with calibration or only with normalization.

| Paradigm | Source | Uniform U8 | Normalization | Calibration | Cal. only | Norm only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plural subject–verb | 62 | 61 | 62 | 62 | 0 | 0 |
| Determiner–noun | 63 | 63 | 63 | 63 | 0 | 0 |
| Anaphor number | 63 | 63 | 63 | 63 | 0 | 0 |
| Distractor noun | 60 | 58 | 60 | 60 | 0 | 0 |

Paired preference disagreements: 0/256. The two allocations made the same grammatical choice on every sampled pair; a paired empirical bootstrap can only resample zero changes.

**Exploratory finite-benchmark bound:** with zero observed disagreements, the 95% upper bound is 45 of the 4,000 available pairs (1.12%). This bounds the possible absolute accuracy difference as well. It treats the frozen seeded selections as independent uniform samples without replacement, conditional on these four fixed 1,000-pair paradigms and this checkpoint. It says nothing about other paradigms or languages; no equivalence margin was specified.

To obtain the bound, for D total disagreeing pairs maximize the chance of missing all of them over their unknown allocation to the four paradigms. That probability is the product of C(1000−d,64)/C(1000,64) across paradigms, maximized by splitting D as evenly as possible because each next disagreement is progressively harder to miss within the same paradigm. The bound is the largest D for which this maximum is at least 0.05. It does not require the 4,000 sentences to be statistically independent.

## Native probe

The original evaluator and the decoded-weight evaluator each scored the first sampled pair per paradigm and policy. Positive margins favor the grammatical sentence. Native source uses the resident FP16 artifact; decoded source uses the original BF16 checkpoint in FP32 arithmetic.

| Paradigm | Policy | Row | Native margin (nats) | Decoded margin (nats) | Same decision |
| --- | --- | ---: | ---: | ---: | --- |
| Plural subject–verb | source | 5 | +4.93772 | +4.94193 | yes |
| Plural subject–verb | uniform | 5 | +1.42393 | +1.45862 | yes |
| Plural subject–verb | norm | 5 | +4.89695 | +4.90335 | yes |
| Plural subject–verb | calibrated | 5 | +4.88040 | +4.86332 | yes |
| Determiner–noun | source | 39 | +4.72590 | +4.72251 | yes |
| Determiner–noun | uniform | 39 | +4.66762 | +4.66191 | yes |
| Determiner–noun | norm | 39 | +4.71607 | +4.70476 | yes |
| Determiner–noun | calibrated | 39 | +4.72340 | +4.72436 | yes |
| Anaphor number | source | 31 | +5.34644 | +5.34520 | yes |
| Anaphor number | uniform | 31 | +5.31771 | +5.30459 | yes |
| Anaphor number | norm | 31 | +5.43579 | +5.43093 | yes |
| Anaphor number | calibrated | 31 | +5.41418 | +5.42250 | yes |
| Distractor noun | source | 19 | +3.17810 | +3.16664 | yes |
| Distractor noun | uniform | 19 | +3.34105 | +3.32800 | yes |
| Distractor noun | norm | 19 | +3.21116 | +3.20156 | yes |
| Distractor noun | calibrated | 19 | +3.20031 | +3.19575 | yes |

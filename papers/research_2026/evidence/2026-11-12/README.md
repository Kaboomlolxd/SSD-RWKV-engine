# Evidence for the 12 November manuscript revision

This directory contains a new local numerical experiment and a reanalysis of
the October records. It contains no physical SSD experiment, downstream task
evaluation or clean-machine reproduction.

## Component experiment

The frozen protocol selects six new, nonoverlapping windows, two from each
of the October source files. It rejects overlap with the prior 0.1B windows.
Each state starts fresh, consumes 256 context tokens and scores 512 targets.
There are 3,072 target losses per policy and 27,648 across nine policies.
Training overlap with the checkpoint is unknown.

| Control treatment | Mean loss change versus native, nats/target |
| --- | ---: |
| All controls U8, group 128 | +0.314384 |
| U8, preserve all normalization | +0.003139 |
| U8, preserve normalization scales | +0.137577 |
| U8, preserve normalization biases | +0.012701 |
| U8, preserve attention normalization | +0.011736 |
| U8, preserve block normalization | +0.305369 |
| Other controls native, normalization rounded to FP16 | +0.000031 |
| Other controls native, normalization through BF16 | 0 |

Bias and scale preservation use the same 5,860,112 encoded control bytes.
The comparison is exploratory. Bias and location treatments overlap, so they
cannot identify a single dominant tensor or be added as independent effects.

Preserving all normalization beats all-U8 in all six windows. The paired
mean is -0.311246 nats per target. Its ordinary window-bootstrap interval is
[-0.402727, -0.218667]; resampling within fixed source files gives
[-0.362290, -0.260201]. These intervals describe selected windows in three
fixed files, with no population-level or equivalence interpretation.

The normalization source values are BF16, while their native allocations use
four bytes per element. Passing them through BF16 changes no native payload
or target loss. FP16 rounding changes three payloads, with maximum source
absolute error 2.9802322387695312e-8. These checks distinguish the tested
affine-U8 sensitivity from a universal need for FP32. They do not change the
native allocation dtype or evaluate reduced-precision accumulation.

## Records and provenance

- `normalization_protocol.json` was written before new candidate scoring,
  after the October results were known. The runner hash fixes the script.
- `normalization_windows.json` was written before scoring and duplicates the
  window specifications inside the complete record for inspection.
- `normalization_components.json` contains complete per-target losses,
  treatment-specific reconstruction errors, native payload-change flags,
  byte accounting and exact dense round-trip checks.
- `normalization_analysis.json` recomputes the means and paired contrasts
  after validating identities. It also records source-stratified intervals,
  leave-one-source-out means and consecutive 128-target segments. Segments of
  a recurrent trajectory are dependent, not extra replications.
- `normalization_provenance.json` is a post-start inspection of source tensor
  dtypes, native allocation sizes and backend-library discovery. The initial
  runner independently records its pre-scoring environment and module
  hashes. The dirty Git HEAD alone does not identify the working tree.
- `validation_checks.json` records window disjointness, agreement with a
  separate reanalysis, exact BF16 target-row equality and the equal-byte
  scale/bias comparison. The direct bias-minus-scale interval is a later
  descriptive comparison.
- `followup_audit.json` is a reanalysis of the October per-target records. It
  checks target IDs, hashes, paired windows, codec byte formulas, recorded
  means, system medians, provider bytes and decoded-text equality. Its
  intervals and leave-one-source-out effects add sensitivity analysis, not
  new inference measurements.
- `source_review.json` records targeted official-policy and primary-paper
  excerpts, retrieval date and response hashes. Excerpts do not constitute an
  exhaustive literature review.

The completed record supersedes the temporary checkpoint written during the
run. That temporary file was removed only after its complete result list was
checked against the final record. Existing October records were preserved.

Commands for native reruns and offline reanalysis are in `../../REPRODUCE.md`.
Use a fresh output directory. Numerical scoring uses the local CPU engine;
policy bytes describe representations before pack alignment, and inference
uploads dense tensors. No process-memory or packed-speed result follows.

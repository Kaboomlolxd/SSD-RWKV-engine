# Tiny-checkpoint replication of shared-layer scaling

## Result

The same four-token, warm-file-cache protocol was run on a second standard
RWKV-7 G1D checkpoint, the repository's two-block 0.01B benchmark model. The
shared path produced exact greedy-text parity in all 16 paired trials, with
four generated tokens per session verified at the backend decode boundary.
Median independent-to-shared time ratios were 1.97x, 1.56x, 2.33x and 2.05x
at 1, 2, 4 and 8 sessions. Timing was variable for the subsecond cases: the
four paired ratios at two sessions ranged from 0.63x to 3.43x, and its
descriptive bootstrap interval includes 1.

| Sessions | Independent median (s) | Shared median (s) | Paired speedup median | Descriptive 95% bootstrap interval | Independent aggregate tok/s | Shared aggregate tok/s | Exact text parity |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.199 | 0.103 | 1.97x | [1.03, 2.63] | 20.08 | 38.66 | 4/4 |
| 2 | 0.262 | 0.172 | 1.56x | [0.63, 3.43] | 30.51 | 46.49 | 4/4 |
| 4 | 0.496 | 0.213 | 2.33x | [1.33, 2.57] | 32.28 | 75.21 | 4/4 |
| 8 | 0.991 | 0.441 | 2.05x | [1.81, 2.86] | 32.28 | 72.62 | 4/4 |

The independent counter audit recorded logical provider traffic of 19.46,
38.92, 77.84 and 155.69 MB for 1, 2, 4 and 8 sequential sessions; shared
traffic was 15.57, 19.46, 27.25 and 42.81 MB. This is a 20%, 50%, 65% and
72.5% reduction, respectively. These are logical provider bytes, not device
reads. The paired timing results and the audit are preserved in
[results.json](results.json), [counters.json](counters.json), and
[audit.json](audit.json).

## Interpretation

The provider-byte reductions reproduce the same session-count pattern as the
0.1B study, and exact outputs are preserved. This adds a small model-size
replication of the mechanism. The model is only a two-layer benchmark
checkpoint, so it does not establish that the timing ratios transfer to
commercially sized models. The batch-one and batch-two timings are too short
and variable for a precise performance estimate. Both checkpoints use the
same host, backend and shared implementation; this is not an independent
hardware or software replication. Neither study measures physical SSD traffic,
arrival-driven scheduling, tail latency, energy or total-memory limits.

## Reproduction

The weights-only pack used for this experiment was built locally from the
listed checkpoint; large model inputs are not included in the repository:

```powershell
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime `
  --input test_model/rwkv7-g1d-0.01b-bench.pth `
  --output _local_paper_studies/2026-11-25-shared-scaling-001b `
  --pack-codec none --pack-layout layer_grouped
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_scaling.py `
  --pack _local_paper_studies/2026-11-25-shared-scaling-001b `
  --checkpoint test_model/rwkv7-g1d-0.01b-bench.pth `
  --out-dir papers/research_2026/evidence/2026-11-25-shared-scaling-001b
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_scaling.py `
  --counters-only `
  --pack _local_paper_studies/2026-11-25-shared-scaling-001b `
  --checkpoint test_model/rwkv7-g1d-0.01b-bench.pth `
  --out-dir papers/research_2026/evidence/2026-11-25-shared-scaling-001b
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/audit_shared_scaling.py `
  --evidence-dir papers/research_2026/evidence/2026-11-25-shared-scaling-001b
```

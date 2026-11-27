# Shared-layer recurrent inference scaling

## Result

On one standard RWKV-7 G1D 0.1B BF16 pack, the existing shared-layer batch
path completed the same greedy generations exactly as sequential independent
requests at all four tested session counts. With four new tokens per request,
the full four-token allowance was produced in every session. A separate
counter audit intercepted exact token lists at the backend decoding boundary
and matched its text outputs to every timing replicate. The median
generation-only speedup was 1.16x, 1.76x, 2.25x and 2.64x for
1, 2, 4 and 8 simultaneous sessions. Aggregate generation throughput at eight
sessions rose from 1.12 to 2.54 tokens/s. The eight-session ratios varied
substantially across the four paired trials (1.25x–2.83x); the bootstrap
interval is descriptive and based on only four host-level pairs.

| Sessions | Independent median (s) | Shared median (s) | Paired speedup median | Descriptive 95% bootstrap interval | Independent aggregate tok/s | Shared aggregate tok/s | Exact text parity |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.777 | 2.392 | 1.16x | [1.05, 1.67] | 1.44 | 1.67 | 4/4 |
| 2 | 6.117 | 3.234 | 1.76x | [1.46, 2.34] | 1.31 | 2.47 | 4/4 |
| 4 | 15.155 | 6.584 | 2.25x | [2.15, 2.36] | 1.06 | 2.43 | 4/4 |
| 8 | 28.476 | 12.587 | 2.64x | [1.25, 2.83] | 1.12 | 2.54 | 4/4 |

The paired raw results are in [results.json](results.json). Pair order
alternated between independent-first and shared-first. A separate one-pair
counter audit in [counters.json](counters.json) recorded the logical provider
bytes for each condition. At 1, 2, 4 and 8 sessions, independent requests
issued 0.907, 1.814, 3.628 and 7.256 GB, respectively; the shared sweeps
issued 0.726, 0.907, 1.270 and 1.995 GB. The observed reductions were 20%,
50%, 65% and 72.5%. These are application/provider counters, not physical
SSD-device bytes, and the counter audit is one observation per condition.

## Method and scope

The frozen protocol is [protocol.json](protocol.json), the
[counter/token audit](audit.json), and the
[runner](../../experiments/shared_scaling.py). The model and
pack hashes are embedded in both records. The host was Windows 11 on an Intel
Core Ultra 7 258V with eight logical CPUs; Python 3.14.3 and PyTorch
2.13.0+cpu were used. The BF16 checkpoint and packed weights were about 382
MB each. ChatRWKV ran on CPU in streaming mode. Each measured condition had
four tokens per prompt, one discarded warmup per mode and batch size, and four
counterbalanced timing pairs. Engine initialization was excluded from the
primary generation time and separately recorded.

This is a warm host-file/page-cache result. It uses one checkpoint, one host,
one backend, fixed short prompts and four-token continuations. It does not
measure SSD device traffic, cold-start behavior, asynchronous arrivals,
fairness, long-form throughput, energy, or a memory cap. It shows that the
implemented shared path preserves greedy output and improves this fixed-batch
workload on this path. It does not establish a general scaling law for RWKV-7
or recurrent models. The four-pair intervals describe timing variation within
this run; prompt sessions are not independent host replications.

## Reproduction

From the repository root:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_scaling.py
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_scaling.py --counters-only
```

The second command writes a distinct counter audit and does not overwrite the
timing record.

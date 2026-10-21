# Reproduction notes

## Status

The commands below describe the experiments that produced the figures in the manuscripts. The research archive lives at `_local_paper_studies/2026-10-21` in the author's checkout and is excluded from Git. It contains the scripts and results, but is not included in this paper package. As shared, this package does not let an outside reader reproduce the numbers. Before a conference submission or a Zenodo deposit, publish a reviewed version of that archive and replace local paths with a stable artifact DOI.

The engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. No engine source changes were made for these studies. The environment was Windows 11, Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, PyTorch/OpenMP thread counts of 4, native rwkv.cpp thread count 1, seed 20261021.

## Data and checkpoint identity

The text studies use public, preprocessed test files. They are selected windows, not full-corpus perplexity runs. Checkpoint training overlap is unknown.

| Input | Source | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| WikiText-2 test | [PyTorch examples](https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt) | 1,256,449 | `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0` |
| Penn Treebank test | [wojzaremba/lstm](https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt) | 449,945 | `dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0` |

The 0.1B checkpoint file `rwkv7-g1d-0.1b-20260129-ctx8192.pth` is identified in the local archive by SHA-256 `e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f`. The converted FP16 file is identified by `f4d9f86ead5af46e3b5e348f8655096f18351ed8a80e014c6305c4a611b047f5`. The weights are not redistributed here. The batch experiment uses the existing dense `test_model/runtime_pack`. Its exact manifest and payload hashes are retained in the local artifact manifest.

## Common text protocol

Each candidate is evaluated against native FP16 on the same 1,024 targets. Eight windows each use 32 context tokens and 128 scored targets. Recurrent state resets at each window. The first pilot uses endpoint-spaced windows. The complementary replication uses midpoint starts fixed in advance by `floor((i + 0.5) * (L - 161) / 4)` for `i = 0, 1, 2, 3`, separately in each file. The second pilot uses the same files at different positions, so it is not an independent-corpus replication. Window-bootstrap intervals are conditional on these eight selected windows and must not be treated as population confidence or an equivalence test.

## Commands

Run one study at a time from the repository root so the CPU timings do not overlap. The commands below reproduce the analyses as run; if input files are missing, the local study script downloads only the two small text files identified above.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"

# Recurrent-control precision
& $P "$S/round2/experiments/quality_research.py" families
& $P "$S/round2/experiments/quality_research.py" corpus
& $P "$S/round2/experiments/quality_research.py" control_factorial
& $P "$S/round3/experiments/replication.py"

# Fixed-budget LUT metadata
& $P "$S/experiments/paired_lut_quality.py"
& $P "$S/round2/experiments/quality_research.py" corpus
& $P "$S/round3/experiments/replication.py"
& $P "$S/round3/experiments/analyze_replication.py"

# Packed execution and reuse
& $P "$S/experiments/run_studies.py" codecs
& $P "$S/round2/experiments/systems_research.py" reuse

# Shared-layer sessions
& $P "$S/round2/experiments/systems_research.py" batching

# Exact state continuation
& $P "$S/experiments/run_studies.py" states
& $P "$S/round2/experiments/systems_research.py" continuation

# Lifetime-aware promotion
& $P "$S/experiments/run_studies.py" promotion
& $P "$S/round2/experiments/systems_research.py" reuse
& $P "$S/round2/experiments/systems_research.py" promotion
```

The first pilot, midpoint replication plan, raw JSON outputs, per-window measurements, environment notes, and artifact hashes live in the private local study archive. Run sequence matters for CPU timing. The state continuation command also uses saved state DAGs created by the first state study. The promotion oracle is based on local component timings, and the heterogeneous-matrix study evaluates the planner in advisory replay rather than through live layer promotion.

## Claim boundaries

- The recurrent-control comparisons quantize selected tensors and upload dense reconstructions. They do not measure packed-runtime speed or establish all-checkpoint quality.
- The LUT repair format improves on the tested uncorrected baseline but remains far from native loss. No deployment-quality claim follows.
- CPU decode and reuse tests use warm in-memory payloads on one host. They do not measure physical SSD throughput or end-to-end service latency.
- Batch outputs match as decoded text. The timing experiment uses simultaneous short requests and a warm page cache; it does not measure first-token latency, fairness, or arrivals.
- State restore checks are exact for the tested states. They do not prove crash durability or acceptable production tail latency.
- Promotion is evaluated by measured-cost replay and a small workload oracle. It does not show a live whole-engine latency gain under an equal process-memory cap.

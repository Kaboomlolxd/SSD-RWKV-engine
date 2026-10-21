# Exact recurrent-state storage: Branching, compression and restore cost

Jincheng Shen · Project report · 21 October 2026

## Abstract

Recurrent states can be stored as exact compressed snapshots or content-addressed XOR deltas. We evaluate both choices with actual RWKV-7 states. The first study restores 51 trace states and real branches exactly; depth-seven deltas save 4.7% versus compressed full nodes, with a large restore penalty. The follow-up checks sixteen-token continuations and repeated warm restores. Saved and restored continuations match tokens, final logits and final state bit for bit, including three independent fresh-prefix comparisons. The evidence favors measuring reuse and restore cost before allowing deeper delta chains.

## 1  Introduction

A recurrent model summarizes its processed prefix in a fixed-shape state. Saving that state can avoid recomputing the prefix when a session resumes or follows a different continuation. With many sessions and branches, the storage system must decide which states remain in RAM and how disk copies are represented.

The project implements two complementary components. A state DAG names exact states by content and optionally stores a child as a delta from a parent. A parking store keeps hot copies in a byte-bounded RAM tier and writes portable snapshots to disk. This draft evaluates their correctness and costs using actual model states.

## 2  Mechanism

The DAG hashes a descriptor and the serialized state bytes. The descriptor records tensor layout, state kind and the last token. Re-inserting the same descriptor and bytes returns the existing node. For a compatible parent payload, the writer compares compressed full bytes with compressed XOR bytes and selects the smaller payload. Periodic full nodes bound the number of ancestors required for restoration.

Loading a delta recursively restores its parent, applies the XOR and checks the payload checksum. Branches share a parent without changing its stored content. This gives exact numerical restoration. A model or tokenizer identity is not part of the current DAG node descriptor, so the caller must bind the graph to the correct model externally.

The parking store writes an atomic snapshot before retaining a RAM copy. It uses an LRU of serialized state bytes, returns deep copies, and can check backend and model/tokenizer fingerprints. The RAM cap covers state payloads in this tier. It does not bound Python overhead or total process memory.

## 3  Evaluation

The native FP16 0.1B model generates three traces. Each trace includes the prompt endpoint and 16 greedy transitions, for 51 states total. Each serialized state contains 608,256 FP32 values and occupies 2,433,024 raw bytes. We store the same traces with checkpoint intervals one, four and eight, corresponding to maximum delta depths zero, three and seven.

We compare restored payload bytes and last-token metadata for all 51 states, then test two real branches and exact duplicate insertion. A second pass uses a parking store capped at two state payloads. Store and restore times include the existing compression and serialization paths. They are warm filesystem measurements.

Table 1. Real-state DAG storage and median operation times.

| Max. delta depth | Stored MiB | Store, ms | Restore, ms |
| --- | --- | --- | --- |
| 0 | 111.79 | 92.4 | 18.7 |
| 3 | 107.26 | 406.2 | 136.5 |
| 7 | 106.48 | 657.8 | 331.9 |

All three configurations restore 51/51 trace states exactly. Raw payload size is 118.34 MiB. The zero-depth row compresses each state independently and includes the same DAG headers.

## 4  Results

Allowing deeper chains reduces storage, but the largest gain over compressed full nodes is 4.7%. At depth seven, median restore time is 17.7 times the zero-depth value. Parent traversal, decompression and the current Python bytewise XOR implementation contribute to this cost. The result does not establish a good default depth for interactive serving.

The separate parking pass stores and reloads all 51 states exactly. Its RAM state bytes peak at the configured 4,866,048-byte cap. Median write time is 6.72 ms and median restore time is 14.66 ms. Sequential retrieval yields 51 disk hits because the two-entry cache cannot retain the working set.

## 5  Continuation and repeated restore

The follow-up selects one fixed state identity per depth in the interval-eight DAG, 8 identities total. Across three checkpoint settings, all 24 DAG restores match their direct references through sixteen generated tokens, including token IDs, final logits and final state bytes. All three disk-only parking restores also match.

Three fresh prefix tests add an independent uninterrupted comparison. They save native state before the final prompt token and mark that token pending, as required by the resume API. Restored API generation and a manual native continuation match bit for bit. This avoids consuming the final prompt token twice.

Table 2. Repeated warm restore; one selected identity per original depth.

| Checkpoint interval | Restores | Median, ms | Mixture p95, ms |
| --- | --- | --- | --- |
| 1 | 168 | 12.15 | 18.29 |
| 4 | 168 | 170.28 | 330.58 |
| 8 | 168 | 413.39 | 740.19 |

Each identity receives 21 loads. Mixture percentiles are descriptive for this fixed selection; per-identity samples remain in the raw evidence.

## 6  Scope and related work

The DAG descriptor lacks model identity, so callers must bind it externally. Parking uses a model fingerprint. Checksums and atomic file replacement do not prove crash durability. The study omits real arrival traces, power failure and storage contention.

Marconi studies recurrent and hybrid prefix caching [1]; PagedAttention studies session memory sharing for Transformers [2]. Exact serialization, hashes and XOR deltas are established techniques. The contribution here is a measured recurrence-specific tradeoff, including modest storage gains and expensive restores.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/experiments/run_studies.py" states
& $P "$S/round2/experiments/systems_research.py" continuation
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Pan et al. Marconi: Prefix Caching for the Era of Hybrid LLMs. 2024. arXiv:2411.19379. https://arxiv.org/abs/2411.19379

[2] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. 2023. arXiv:2309.06180. https://arxiv.org/abs/2309.06180

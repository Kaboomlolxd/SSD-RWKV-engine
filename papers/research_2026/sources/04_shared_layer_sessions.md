# One layer, several sessions: Shared-weight recurrent inference on a CPU

Jincheng Shen · Project report · 21 October 2026

## Abstract

A recurrent runtime can load a layer once and advance several session states before releasing it. We evaluate that schedule through one API: repeated singleton generate_batch calls versus a shared generate_batch call. Five alternating pairs at each size generate eight tokens per session. At four sessions, median total time changes from 16.493 to 4.658 seconds, a 3.54-fold ratio. All decoded output text matches. These warm-cache native measurements support sharing layer preparation across sessions, with limits on latency and physical storage claims.

## 1  Introduction

Independent sessions use the same model weights and different recurrent states. A conventional session-at-a-time schedule repeatedly walks the model for each session. A layer-at-a-time schedule can load one layer, apply it to all active sessions and then continue. The change is useful when loading or preparing weights is expensive relative to the extra session computation.

The project has implementations in ChatRWKV and the native rwkv.cpp backend. The native route shares the Python-side layer schedule and calls the existing per-layer evaluator for each session. It does not require one large matrix multiplication over a batch. This makes shared loading available even when the backend exposes a session-oriented layer interface.

## 2  Mechanism

Each session owns its recurrent state and current activation. At a decoding step, the runtime loads the next layer once, then advances each session through that layer with its own state. After all layers finish, each session chooses its next token independently. Greedy decoding should therefore produce the same output as separate execution when arithmetic order within a session is preserved.

Prompt prefill uses a related layer-outer schedule. Prompts can have different lengths. The runtime retains separate activations and recurrent states, and shares ordinary layer weights. Token-dependent lookup rows, including those used by the DeepEmbed paths elsewhere in the project, remain session-specific. This draft measures ordinary RWKV-7; it makes no new DeepEmbed throughput claim.

The mechanism reduces repeated layer preparation across sessions. It does not reduce each session's arithmetic or promise that a user's first token arrives sooner. Admission, deadlines and fairness need a serving policy above this schedule.

## 3  Evaluation through the same API

We use the dense BF16 0.1B runtime pack, the native backend and one loaded engine. Prefetch, decoded provider retention and disk decoding caches are disabled. Each size receives singleton and shared warm-up calls. Timing includes prompt prefill and eight generated tokens per session, while excluding engine load.

Independent service calls generate_batch([prompt]) once per session. Shared service calls generate_batch(prompts) once for the group. Five paired repeats alternate order for one, two and four sessions. Both conditions use the same public entry point, backend and retained engine. This controls the different API paths in the first experiment.

Table 1. Total time for all sessions, five paired repeats.

| Sessions | Singleton calls, s | Shared call, s | Ratio |
| --- | --- | --- | --- |
| 1 | 4.404 | 4.495 | 0.98x |
| 2 | 8.227 | 4.119 | 2.00x |
| 4 | 16.493 | 4.658 | 3.54x |

## 4  Results

The paired four-session speed ratios range from 3.03 to 3.82. All fifteen pairs return matching decoded text. This is output-text parity through the public API; it is not a separate claim about raw token-ID equality.

Logical streamed-byte counters at four sessions are 5804.7 MB summed over singleton calls and 1451.2 MB for a shared call. These are engine counters, not measured physical SSD traffic. The raw per-call metrics are preserved.

## 5  Interpretation and limits

The result survives a common API and a reused engine. The one-session control shows the residual variability of that comparison. Larger groups amortize layer preparation, but the experiment does not isolate every fixed call cost within the scheduler.

The small pack fits in the page cache. Native layer-cache occupancy reaches 15,114,240 bytes while provider counters report zero retained bytes. These counters do not measure physical SSD traffic. The comparison concerns warm streaming and staging, and cannot establish scaling with SSD bandwidth or model size.

All sessions arrive together and use short fixed-length requests. Aggregate completion time omits admission delay, per-session first-token latency, fairness and cancellation. Continuous arrivals and unequal session lengths are the next useful workloads. A scheduler ablation that disables sharing within the same native implementation would further isolate the mechanism.

## 6  Related work and conclusion

FlexGen already uses scheduling and batching to amortize movement [1]. PagedAttention addresses memory use and sharing for Transformer sessions [2]. The project applies layer sharing to separate recurrent states. This study supplies matched native evidence for that implementation, without claiming that weight-stationary batching is new.

## Reproducibility

Run from the repository root in PowerShell after placing the author's local experiment archive at `$S`. These are the commands used for the reported result. They rerun the experiment and write outputs under the ignored study folder. The tested engine revision is `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The machine was Windows 11 with an Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, and OMP/MKL/RWKV thread counts 4/4/1.

```powershell
$P = ".venv-cpu/Scripts/python.exe"
$S = "_local_paper_studies/2026-10-21"
& $P "$S/round2/experiments/systems_research.py" batching
```

The experiment scripts, raw outputs, text inputs, and checkpoint access are intentionally not included in this repository. This manuscript is therefore not yet an artifact-complete public reproduction release.

## References

[1] Sheng et al. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. 2023. arXiv:2303.06865. https://arxiv.org/abs/2303.06865

[2] Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. 2023. arXiv:2309.06180. https://arxiv.org/abs/2309.06180

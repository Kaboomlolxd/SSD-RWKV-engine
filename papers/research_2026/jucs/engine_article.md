# SSD-RWKV: Sharing weights and bounding deployment costs in CPU recurrent inference

## Abstract

SSD-RWKV is a CPU inference engine for packed recurrent language models. On a staggered HTTP trace for a 0.1B model, grouping queued requests reduced median completion time from 61.12 to 47.51 seconds and logical provider work by 30%, with matching responses and essentially the same peak private commit. For a 2.9B model, a 35.5 KB native plan replaced a 5.90 GB planning checkpoint. Fetching packed embedding rows on demand let the same model complete a trace twice under a 3.5 GiB private commit cap that stopped both dense-embedding runs. At 5 GiB, where both paths completed, row lookup cut peak private commit by about 27% with bitwise matched final logits and state. Reusing 80 tokens from a primed 2.9B system instruction reduced median time to first token from 50.99 to 5.14 seconds with exact output parity. All timings describe one Windows CPU host.

## Introduction

The recurrent state of RWKV-7 stays fixed in size as an individual sequence grows [@rwkv7]. A deployment must still find memory for several gigabytes of model weights, intermediate allocations and each live session. Moving weights out of private memory is only one part of that problem. It can introduce extra data movement and reconstruction, and its benefits depend on the scheduler and on which tensors are packed.

We use SSD-RWKV to ask three questions. How much repeated provider work does a layer-outer schedule avoid when the same CPU process handles a staggered trace? Can a weight pack run by itself under a constrained private memory budget once the native plan has been separated from the source checkpoint? What does an operator give up by choosing a smaller resident representation instead? The contribution is the implementation of these choices and an evaluation that separates request scheduling, installation size, memory limits and fidelity.

Systems such as FlexGen and LLM in a Flash manage weight placement and reuse to work within memory constraints [@flexgen,flash]. PagedAttention reduces serving memory overhead for Transformer attention, while Marconi studies prefix reuse for hybrid state-space architectures [@paged,marconi]. We study a different resource contract: a CPU weight provider supplies a layer to multiple recurrent sessions while their states remain separate. RWKVQuant studies low-bit representations for the RWKV family [@rwkvquant]. The present work holds the model family fixed to examine deployment and quality tradeoffs in a concrete engine; unmatched published benchmark scores do not serve as our experimental controls.

## Engine design and measurements

A manifest associates each tensor with a shape, codec, offset and stored length. A provider locates those bytes, manages retained data, and either materializes a tensor or passes a packed representation to the backend. The native loader derives layer plans from tensor descriptors. For compatible streaming packs, the engine can bind the descriptors to the manifest and weight file, leaving the full reference checkpoint out of deployment. The model still needs a vocabulary head, embeddings, scratch and state, so the provider's byte count cannot substitute for an operating-system memory measurement.

The scheduler can order work by request or by layer. In the latter case it applies the same layer to each current session before moving on. Each session owns its recurrent state and samples from its own logits. If $k$ sessions need the same layers at a generation step, independent execution requests up to $k$ copies of the layer bytes, whereas the shared schedule requests one set and still performs $k$ state updates. This predicts a reduction in provider work for compatible requests. It does not predict a $k$-fold latency gain or a reduction in physical reads. We test this mechanism in a fixed batch and through an HTTP queue. We separately measure worker replication, which can run requests concurrently at the cost of multiple model and runtime instances.

We distinguish four units: weight-file bytes on disk, logical provider bytes requested during inference, process working set and job private commit. A cache can satisfy logical reads without touching storage. File-backed pages can contribute to working set without counting against a private commit cap. We report bytes in decimal GB and use GiB for binary memory caps. The reported experiments use one Windows CPU host (Intel Core Ultra 7 258V).

{{http_method}}

{{commit_method}}

## Results

### Sharing a layer across active sessions

The primary experiment pairs singleton execution with a shared batch of four for the same 0.1B packed model, prompts and 16 generated tokens per session. Across five alternating pairs, the median four-session completion ratio was 3.52 (39.54 s sequential and 11.23 s shared, reported separately). Logical provider bytes fell by 75%. A separate correctness probe inspected 112 predicted-token positions: tokens and state bytes matched singleton references, with maximum absolute logit difference 0.000038147. These results demonstrate a fixed-batch mechanism with warm file cache. The public batch interface exposes continuation state only for the first session.

A separate four-token sweep at one, two, four and eight sessions used the same 0.1B checkpoint and an additional two-layer 0.01B checkpoint. It reproduced the logical-byte reduction and exact output tokens. At eight sessions both showed 72.5% fewer logical provider bytes; timing varied from one checkpoint to the other. An exploratory RWKV-7a run also supported the pattern on one deep-embedding pack. The technical report preserves the paired trials and distinguishes logged and normalized provider counters.

### Independent HTTP workers

With the 0.1B BF16 pack and local simultaneous request waves, four workers delivered 2.20 aggregate tokens/s at four requests and 2.03 at eight, versus 1.27 and 1.36 with one worker. Summed worker RSS at the final health snapshot was 4.03 GB versus 1.03 GB. Outputs matched and the full measured cohort had no failed or rejected requests. At the higher worker count, median time to first token increased even though aggregate throughput improved. These measurements show a concurrency and memory tradeoff on the worker path. They do not compare that path against the fixed batch through the same endpoint.

{{http_result}}

{{plan_result}}

{{commit_result}}

### Reusing repeated system instructions

An exact-prefix cache can skip shared leading token IDs while retaining one real request token for next-token scoring. A regression replay explains why the full request must be tokenized before choosing the split: separately encoding instruction and suffix changed six of seven deliberately selected tokenizer-boundary examples in the legacy path. The corrected method caches only matching leading IDs. On a miss, each layer saves its recurrent state at the cut during the ordinary weight sweep, then evaluates the suffix while that layer's weights are still active. The cold call therefore preserves output while using one provider sweep.

We measured disabled, cold and warm requests with two questions sharing 80 of 88 or 92 input tokens. A fresh engine primed its in-memory cache using the other question before the timed calls. Across three order-balanced 2.9B rounds, median time to first token was 50.99 seconds disabled and 5.14 seconds warm. The two output tokens, final logits and state matched in every round. Cold requests had the same logical provider bytes as disabled requests. At 0.1B, warm median time to first token was 1.44 rather than 8.41 seconds across six rounds. The 2.9B recurrent-state entry contains 21.6 MB. Priming is outside the measurement; the study does not estimate production hit rates, disk traffic or HTTP behavior.

### Device reads during native inference

We replayed a five-token request using the 2.9B native pack, the same aligned reader and a warmed file in both conditions. The only reader change was whether Windows bypassed its file cache. Across three paired fresh processes, each run produced the same tokens and 19.62 GB of logical provider traffic. The device counter registered 2.53--20.02 MB with buffered reads and 19.624--19.660 GB without buffering. In the unbuffered arm the counter was within 0.2% of the aligned bytes returned by the reader. Median completion times were 33.70 and 38.10 seconds respectively, with mixed within-pair ordering. This establishes storage-active generation in the unbuffered control. The counters also include unrelated reads on the device and do not separate SSD latency from CPU work or expose SSD controller caching.

### Why prefer the streamed U8 representation?

An earlier same-input comparison ranked the resident Q4_K model fastest of three configurations on a repeated 16-token request (4.77 seconds, versus 6.45 for resident FP16 and 12.86 for streamed U8). On 384 selected text targets, the U8 pack raised mean negative log likelihood by 0.0038 nat and reproduced 97.92% of the reference top-one predictions. Q4_K raised the same loss by 0.1591 nat and reproduced 82.81%. These are different codec and execution choices; they show an available latency-versus-fidelity tradeoff for the specific artifacts. They do not give a population estimate for fidelity or establish downstream accuracy.

In a separate 2.9B pack, retaining BF16 normalization added 802,816 bytes (0.022%) and passed a numerical gate that uniform U8 failed. At equal weight-file bytes, calibrated allocation reduced divergence from FP16 at both tested sizes but changed no sampled English grammar decisions relative to normalization alone. The extended report records these separate pack variants and their evaluation.

## Discussion

Choose the execution path by the binding constraint. Batch when requests can share a sweep, and budget additional commit if replicating workers. For tightly constrained deployment, count required files and check temporary allocations under the intended limit. Q4_K offers lower observed latency with a fidelity cost in the tested evaluation.

The results concern one CPU host and mostly fixed workloads. The cap experiment cannot estimate tail latency or minimum installed memory. In the measured 2.9B path, 256-token prefill took roughly 99 to 167 seconds even though selecting embeddings contributed little to that time. The current native layer plan processes prompt tokens through a per-token recurrent graph; applications with interactive latency limits should measure prefill separately from memory feasibility. The quality evidence covers selected continuation windows and a limited grammar diagnostic. Priorities for replication include an independent host, a broader arrival mix, a worker-pool comparison at matched total CPU and storage measurements under system memory pressure.

Repeated instructions offer one way to reduce this prefill cost. The companion study caches the exact recurrent state after the shared token prefix and captures it during the ordinary layer sweep on misses. Reusing 80 of 88 or 92 input tokens on the 2.9B pack lowered median first-token time from 50.99 to 5.14 seconds across three order-balanced rounds with matching output and final state. This in-memory study primes the prefix outside the timed request and does not test HTTP traffic or the frequency of cache hits.

## Conclusion

SSD-RWKV makes several costs of CPU recurrent inference measurable. The study reports complete requests, checked input and output identities, and the resource counters each policy changes. The accompanying protocols let another group repeat those comparisons.

## Data and code availability

The companion technical report and evidence contain the input identities, request protocols, raw output records, analysis code and instructions for native reproduction. Model checkpoints, generated weight packs and compiled libraries are separate inputs. The [engine repository](https://github.com/Kaboomlolxd/SSD-RWKV-engine) identifies the project; use the recorded source and input identities for the experiments. The article, evidence and software have separate license terms.

OpenAI Codex (GPT-6) assisted with study design, implementation, local experiment execution, analysis, figures and drafting. The author should confirm the complete disclosure and corresponding contact details before this reading copy is submitted.

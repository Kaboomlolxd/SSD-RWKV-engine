# Native RWKV-7 system prefix caching

Use `--state-cache --system-prefix TEXT` with the native rwkv.cpp CPU
streaming path to reuse recurrent state for repeated system instructions.
The warm request still needs a weight sweep to process its remaining
tokens. The option applies to the system prefix path; the HTTP shared
queue currently requires state caching to be disabled.

The backend tokenizes the complete request first. It caches only leading
IDs that agree with the separately tokenized instruction, leaving at least
one actual input token for the final logits. This handles token merges at
the instruction boundary and requests consisting entirely of the prefix.
If zero IDs are reusable, it evaluates the whole request normally. Cache
keys use the execution namespace and exact ordered token IDs; old text
keys do not qualify.

On a cold request, each native layer saves its state at the cache
boundary and then processes the suffix before its weights are replaced.
The complete request uses one prefill weight sweep and one vocabulary
projection. The cached state has a memory cost: approximately 20.625 MiB
per entry for the measured 2.9B model, plus transient copies and optional
on-disk storage. Use the cache entry limit for memory-sensitive serving.

The [native replay](../papers/research_2026/evidence/2026-11-25-native-prefix-single-sweep/README.md)
checked 0.1B BF16 and 2.9B grouped-U8 packs. It found exact final output
agreement and no additional logical provider bytes in the observed cold
requests. This does not imply a disk I/O reduction or a latency guarantee.

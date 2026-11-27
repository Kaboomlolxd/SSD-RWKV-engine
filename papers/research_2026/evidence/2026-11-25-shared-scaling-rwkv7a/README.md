# RWKV-7a shared execution cross-variant replication

## Result

The existing ChatRWKV shared-generation path was compared with sequential independent generation on the available RWKV-7a deep-embedding checkpoint and pack. In two paired trials at each of one, two and four sessions, decoded text matched. All sessions generated four tokens. Median independent/shared completion-time ratios were 1.29x, 1.96x and 2.63x. Logical provider bytes were 20%, 50% and 65% lower at those batch sizes.

This gives a second RWKV-7 variant in which the shared path ran correctly and reduced measured completion time and provider work. It strengthens the claim from one standard G1D checkpoint to the tested G1D and RWKV-7a variants in ChatRWKV. It remains same-host, same-engine evidence with two pairs per size; it does not show architecture-wide transfer, production latency, physical SSD savings, or performance of every RWKV-7 model.

## Analysis note

The runner's convenience Boolean named outputs_all_fully_used_four_token_budget is wrong: it compares the number of sessions in a token-count list against the total batch token budget. The saved raw per-session token counts show four tokens for every session in every timing pair. The separate analysis.json recomputes this assertion from the raw arrays. The raw results are preserved as emitted.

## Reproduction

The protocol and runner hashes are in protocol.json. With the local variant checkpoint and pack:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_scaling_rwkv7a.py
```

The runner refuses to overwrite results.json. The exact per-pair values are in results.json; analysis.json contains medians, byte reductions and the corrected token-count audit.

## Scope

Windows CPU, one RWKV-7a checkpoint, one BF16 pack, ChatRWKV streaming, warm host cache, four-token generation cap, batch sizes 1/2/4, two measured pairs per size, and one warmup per mode and size. The study is exploratory and descriptive.

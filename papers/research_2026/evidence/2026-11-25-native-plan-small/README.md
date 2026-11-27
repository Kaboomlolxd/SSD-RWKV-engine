# Native plan replication on a 0.1B BF16 pack

The main native plan experiment tested 2.9B RWKV-7 G1G with grouped U8
weight storage. This replication uses the standard RWKV-7 G1D 0.1B model
with a dense BF16 pack on the same Windows CPU backend. Its metadata plan
contains 339 descriptors and occupies 13,264 bytes. The full native FP16
checkpoint occupies 382,437,228 bytes; the pack payload is 382,760,448
bytes.

For three prompts of different lengths, a plan and full-checkpoint trial
each generated four greedy tokens. Both paths used native layer streaming;
the generated IDs, final logits and recurrent-state bytes matched exactly in
every pair. The protocol fixes hashes for the plan, the native library, the
pack and code. The raw records include both output hashes for each pair.

This extends plan validation to another checkpoint and weight format on the
same host. It does not measure startup gains. The original file remained
present during this run; only the earlier 2.9B experiment tested its physical
absence. With the identified model and pack available, the clean output
directory can be populated using `experiments/native_plan_small.py` from the
research directory. It requires the candidate native library built in
`tmp/native-commit-build` and refuses to overwrite recorded results.

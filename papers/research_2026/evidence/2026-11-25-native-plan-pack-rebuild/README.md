# Reconstructing and running the 2.9B packed deployment

We froze the packer, native plan, library, reference outputs, and checkpoint
identity before building into a new directory. The local PyTorch checkpoint
matched the pinned upstream SHA-256. The rebuilt 3,689,844,744-byte weight
payload had the exact measured SHA-256 and all 1,062 tensor entries matched.
Top-level manifest bytes differed, so the study restored the three archived
pack JSON files after verifying the payload and tensor entries.

With the original 35,504-byte plan, a new native process launched from the
rebuilt directory and generated four tokens. The generated IDs, final
logits, recurrent state shape, and state bytes agreed exactly with the
original full-file reference. The rebuilt directory contained the pack,
metadata, and plan; the probe was configured with the plan as its native
input. The original full checkpoint was not removed from the larger
workspace in this replay. Physical removal was checked in the previous
[plan study](../2026-11-25-native-plan/README.md).

This is a same-host rebuild from the pinned checkpoint bytes and a local
native runtime. It is not a fresh upstream download, cross-host trial,
latency comparison, or new quality certification. The native log and
packer log are preserved with their hashes in `result.json`; the rebuilt
manifest and sidecar precede restoration of the original metadata.

See the [reproduction guide](../../REPRODUCE.md#reconstruct-the-29b-pack-for-the-native-studies)
for the input URLs and the manual rebuild commands. The
`reproduce_native_plan_pack.py` runner can freeze and replay the same
procedure in a fresh pair of output directories.

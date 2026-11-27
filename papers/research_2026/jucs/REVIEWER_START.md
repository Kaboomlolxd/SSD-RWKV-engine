# Reproduce one headline result from a fresh setup

Start with the engine review archive and its matching standalone runtime
source archive. You can inspect the saved comparisons first and then run
the small model to check the native planning result on your machine.

## Inspect without a model

Unpack `engine-review.zip` and work from its root. With Python 3.11 or newer:

```text
python papers/research_2026/jucs/prepare_engine_review.py verify
```

This checks archive members, reconstructs results from the supplied evidence,
and verifies metadata binding for the archived plans. It does not run native
inference. For study details and baseline settings, see `REPRODUCE.md`.

## Execute the 0.1B plan comparison

Unpack `runtime-source.zip` next to the extracted review directory. Follow
its `START_HERE.md` to check the source and build the native library. Install
the source's runtime dependencies in a CPU Python environment. Use a recent
Python supported by the installed PyTorch and Numba versions. From the runtime
root, place the upstream [RWKV-7 G1D 0.1B checkpoint](https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth)
at `input.pth`. For a fresh run:

```text
python -m rwkv_ssd.tools.pack_runtime --input input.pth --output review-pack --model-family rwkv7 --pack-codec none --pack-layout default --scale-group-size 64
python backends/rwkvcpp_ref/python/convert_pytorch_to_ggml.py input.pth reference-fp16.bin FP16
```

The source checkpoint SHA-256 in the 0.1B rebuild record is
`e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f`.

Run the following as one line, replacing `REVIEW` with the unpacked review
root and `LIBRARY` with the built `.dll` or `.so`. Quote paths with spaces.
Choose fresh paths for the plan and result.

```text
python REVIEW/papers/research_2026/jucs/reviewer_native_plan.py --source . --protocol REVIEW/papers/research_2026/evidence/2026-11-25-native-plan-small/protocol.json --pack review-pack --checkpoint reference-fp16.bin --library LIBRARY --plan regenerated.plan --output replication.json
```

The runner checks the exact 382,760,448-byte BF16 weight payload and builds
a fresh plan bound to the regenerated manifest. It compares four greedy
tokens, final logits and final state between the plan and full-checkpoint
arms on the three published prompts. It records the native binary, source,
checkpoint, plan and pack hashes. A successful replication has `all_exact`
set to true and native layer streaming active in each arm. Compare the two
arms on your machine; hashes can differ across compiler and platform builds.
This run does not measure timing or establish minimum physical memory.

If you share a replication, include `replication.json`, the native build
flags, dependency versions and any changes needed to run the recipe. If the
run fails, include the failing command and its log. Either outcome helps
evaluate how readily another group can use the engine.

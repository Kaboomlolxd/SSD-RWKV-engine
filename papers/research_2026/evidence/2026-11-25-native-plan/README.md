# Pack-bound native execution plan

## Research question

Can the rwkv.cpp layer-streaming backend construct a plan from the packed
model's tensor metadata without retaining the complete FP16 native checkpoint
at deployment?

## Result

For the 2.9B RWKV-7 G1G checkpoint, a 35,504-byte plan holds the 899 tensor
descriptors used by the native model loader. It is bound to the hashes of the
pack manifest and weight file, with a third digest over ordered source tensor
metadata. The plan and full-checkpoint paths generated identical four token
IDs, final logits and flattened recurrent state on the recorded greedy request.

The complete pack weight payload is 3,689,844,744 bytes. Counting only the
active weight payload plus the required native planning input, installation
storage is 9,588,478,548 bytes with the FP16 checkpoint and 3,689,880,248
bytes with the plan, a 61.5% reduction in these two model artifacts. This
excludes the tokenizer, engine, native runtime and other files.

The second run temporarily moved the full checkpoint out of its location.
The engine loaded the plan, generated the same tokens, logits and recurrent
state, and restored the original file in a finally block. This confirms
that the tested packed inference path does not need that full native file at
deployment.

Startup was 8.96 s with the plan and 10.09 s with the full file in one
non-counterbalanced pair; a separate plan-only run with the source file absent
took 7.66 s. These descriptive timings do not establish a startup-speed
improvement. Plan construction still needs the full native file once.

## Reproduction

### Check the plan and reassemble its pack

The review bundle contains the original plan and the three exact pack JSON
files under [`pack_metadata/`](pack_metadata/). It contains no model weights.
From the repository root, audit the descriptor stream, raw manifest binding,
and certificate metadata with Python alone:

```powershell
python papers/research_2026/experiments/audit_deployment_metadata.py
```

For a native run, obtain the [2.9B PyTorch checkpoint at its pinned
upstream revision](https://huggingface.co/BlinkDL/rwkv7-g1/resolve/71b1cb540f25fc948691c52934a3775a3b3c3fcc/rwkv7-g1g-2.9b-20260526-ctx8192.pth).
It must be 5,896,273,469 bytes with SHA-256
`3d118ed77fe94e63e6fc0a6afd5a4fac49fe70da4e3d9d91b628951bb55dd798`.
Pack into a new directory using the [source overlay](../../REPRODUCE.md#reconstruct-the-29b-pack-for-the-native-studies).
Only copy the bound JSON into that directory if the new payload and tensor
entries pass the audit. The supplied plan can then be verified against that
directory without constructing the FP16 native file. The archived certificate
identifies the measured pack and its original gates; this step does not run
a new quality evaluation. A fresh pack rebuild is distinct from the
metadata-only audit.

### Rebuild the native library and repeat the full-checkpoint comparison

The native loader changes are in the [source patch](rwkvcpp-native-plan.patch)
against the pinned rwkv.cpp submodule. A fresh checkout needs the patch applied
inside that submodule and the native library rebuilt before running the plan.

In the repository root, an unmodified checkout can build the study backend with:

```powershell
git -C backends/rwkvcpp_ref apply ../../papers/research_2026/evidence/2026-11-25-native-plan/rwkvcpp-native-plan.patch
cmake -S backends/rwkvcpp_ref -B backends/rwkvcpp_ref/build
cmake --build backends/rwkvcpp_ref/build --config Release
```

From the repository root, with the identified model and pack files present:

```powershell
.venv-cpu/Scripts/python.exe -m rwkv_ssd.runtime.native_plan create `
  --checkpoint test_model/rwkv7-g1g-2.9b-20260526-ctx8192-FP16.bin `
  --pack test_model/runtime_pack_2.9b_grouped_quality `
  --output papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan
.venv-cpu/Scripts/python.exe -m rwkv_ssd.runtime.native_plan verify `
  --plan papers/research_2026/evidence/2026-11-25-native-plan/rwkv7-g1g-2.9b.plan `
  --pack test_model/runtime_pack_2.9b_grouped_quality
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_plan_parity.py
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_plan_absent_checkpoint.py
```

The parity runner checks output-token, final-logit and recurrent-state hashes
against a full-checkpoint run. The absent-checkpoint runner temporarily
renames the local source checkpoint and restores it even on an exception.
Both runners refuse to overwrite their evidence records.

## Interpretation limits

This is one Windows CPU host, one 2.9B G1G pack and one short greedy request.
It validates the specific pack, codec and backend revision recorded in the
result JSON. It does not show broad RWKV-7 compatibility, better latency,
lower process RAM, reduced physical SSD traffic or successful deployment on
another host. A clean installation with only the pack and plan should be
retested as a release qualification before making a public portability claim.

## Records

- `protocol.json`: retrospective record of artifact hashes, conditions and claim boundaries.
- `plan_build.json`: record count and source/plan sizes.
- `parity.json`: native full-checkpoint versus plan comparison.
- `parity-release-check.json`: repeat of the same comparison after loader validation changes.
- `absent_checkpoint.json`: plan inference while the full checkpoint was absent.
- `audit.json`: output-parity, artifact-size and mismatched-pack checks.
- `rwkv7-g1g-2.9b.plan`: the generated 35.5 KB deployment descriptor.
- `pack_metadata/`: exact manifest, sidecar and certificate for the measured pack.

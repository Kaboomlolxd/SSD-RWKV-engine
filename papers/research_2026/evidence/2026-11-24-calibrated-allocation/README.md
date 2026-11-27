# Can calibration beat the hand-written BF16 allocation?

The [protocol](protocol.json) was frozen on 24 November 2026 before choosing any vectors. This follow-up directly challenges the simple normalization rule in the [earlier complete-pack experiment](../2026-11-24-matched-budget/README.md). Its original small-checkpoint outcome was known when designing this experiment. No BLiMP outcome or calibrated-pack evaluation was used to choose the rule.

## What the competitor can do

Every source BF16 vector with a single nonunit axis equal to model width competes, regardless of its name or block. This includes the normalization parameters; they are not reserved. Matrices are kept at the same grouped-U8 g32 representation. On each of eight snippets from four distinct literary works, a differentiable FP32 RWKV-7 reference measures the derivative of observed-token mean loss when moving a vector from its source values toward its BF16-rounded grouped-U8 reconstruction. The score is the mean squared **per-snippet directional derivative**, not the raw weight error. The allocation takes the top K scores across the entire network. It may move the budget between blocks. Ties break lexically. This is a calibration baseline, not an implementation of RWKVQuant, a full Hessian, or a search over arbitrary codecs.

The 128 calibration targets come from *Persuasion*, *Alice's Adventures in Wonderland*, *The Wisdom of Father Brown*, and *Stories to Tell to Children*. The evaluation files are different; author/genre overlap and pretraining overlap remain possible. The [tokens](calibration_windows.json) and source hashes identify the exact snippets. The raw compiled runtime and checkpoint identities are pinned in the parent study. The pack builder copies untouched serialized bytes and writes the selected source BF16 bytes, then independently rereads every resulting record. Both the sum of record lengths and the complete aligned weight-file size must match the normalization policy exactly.

## Reusing the actual allocation

An additional [forward-only gradient check](GRADIENT_CHECK.md) compares the archived backward pass with changing the actual weights on all eight calibration snippets at both checkpoints. The smaller step gives the predicted sign on all 32 group/snippet/checkpoint comparisons. The two larger normalization discrepancies at a half step quantify a limitation of the local model.

The [chosen vectors and byte counts](SELECTIONS.md) and [leave-one-file-out check](CROSSFIT.md) document what this rule actually selected. The latter measures held-out local sensitivity and does not substitute for deployed inference. The [0.1B native scorecard](small_native_report.md) gives the actual loss, KL, agreement and recurrent-state changes, plus source-omission results. The [0.1B task review](small_task_review.md) includes per-paradigm counts and explains why a zero-width empirical interval from zero disagreements is not evidence of equivalence.

The [0.1B codec map](small_codec_map.json) and [2.9B codec map](large_codec_map.json) contain the exact selected tensor names and can be passed directly to the existing packer on the **identified** source checkpoint. To construct a new small pack without recalibrating, from the repository root:

```powershell
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth --output _local_paper_studies/replay-calibrated-small --pack-codec scale_u8_grouped --scale-group-size 32 --pack-layout layer_grouped --trinity-quality-preset legacy --codec-map-json papers/research_2026/evidence/2026-11-24-calibrated-allocation/small_codec_map.json
```

Use a new output directory, compare resulting weight-file bytes and SHA-256 with the appropriate pack record, and apply normal qualification before a deployment claim. A tensor name map is not a portable accuracy guarantee on a different checkpoint. The recorded experiment used the verified record-copy builder described above.

The [small](small_cli_replay.json) and [large](large_cli_replay.json) public-packer replays used this CLI and the respective source checkpoint independently of the study's pack builder. Both whole weight files (240,226,312 and 3,688,271,880 bytes) and all 402 and 1,062 tensor entries matched. The serialized JSON manifests have different file digests despite matching tensor entries and metadata values; the byte-equality claim concerns the weights. `experiments/replay_allocation_map.py` repeats this check with a temporary output directory.

## Outcomes and their limits

1. **Native continuation study:** calibrated minus normalization mean NLL at 256 context tokens, each checkpoint separately. All 12 windows from the earlier frozen suite are paired (576 unique targets). Prior 0.1B normalization results were known. Secondary measures: KL from resident FP16, top-1 agreement, and terminal-state relative L2. The same native sequence path, prefix probes, frozen FP16 cache identities and tokenizer are used. This diagnostic does not issue a new quality certificate.
2. **Independent task:** 256 English grammatical minimal pairs, from four agreement paradigms in [BLiMP](https://github.com/alexwarstadt/blimp/tree/3e56b06fcabca9b30822fc66435fca6b1aa40bb1). Each policy scores the complete sentence after input token 0; higher summed log probability of the grammatical sentence counts as correct. All ties count as incorrect. Same four sources, 64 pairs each. Report each model and policy, paired discordances, changes in accuracy and in score margin. Source weights and decoded unrounded g32 parameters are evaluated with a common FP32 PyTorch implementation. This score measures the representation in that numerical implementation, not native runtime performance. Four prespecified pairs per policy are also checked on the native path. The small probe is not a certificate for every decoded prediction.
3. Intervals resample **windows or sentence pairs**, within fixed source files/paradigms. No token-level pseudo-replication, pooled checkpoint inference or equivalence margin. The grammar sample cannot establish open-ended generation quality; a near-zero accuracy change can coexist with a measurable fidelity change.

The [task identifiers and token sequences](task_pairs.json) derive from Warstadt et al. (2020), [BLiMP: The Benchmark of Linguistic Minimal Pairs for English](https://doi.org/10.1162/tacl_a_00321). The original dataset is [CC BY 4.0](https://github.com/alexwarstadt/blimp/blob/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/README.md#license). The task record selects 256 rows and converts their English sentences to RWKV token IDs; it preserves the original row identifiers. Full text files and model weights are not distributed. Third-party data retain their terms.

## Reproduction and audit

Use the pinned engine revision and local assets in the parent study. Keep the reference-logit caches in its work directory. With exact checkpoint files and the Windows CPU environment available, from the repo root:

```powershell
# Use a fresh copy/work destination when reproducing; do not overwrite archived evidence.
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_data.py
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_sensitivity.py select small
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_sensitivity.py pack small
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_native.py small
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_sensitivity.py task small --policy calibrated
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/calibrated_probe.py small calibrated
```

Repeat task and probe for `source`, `uniform`, `norm`, `calibrated`, and both checkpoint sizes. `calibrated_review.py small native`, `... small task`, and `... small probe` audit the corresponding completed records and recompute all estimates without checkpoints. The same commands accept `large`. Calibration and evaluation code identities are in the protocol. Never add model binaries or corpus archives to the evidence directory.

## Completed calibrated comparison

[Results and paired intervals](RESULTS.md) · [0.1B native scorecard](small_native_report.md) · [2.9B native scorecard](large_native_report.md) · [0.1B task and native probes](small_task_and_probe_review.md) · [2.9B task and native probes](large_task_and_probe_review.md).

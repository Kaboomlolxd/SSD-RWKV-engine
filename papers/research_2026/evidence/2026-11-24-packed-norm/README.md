# Complete-pack normalization comparison

This follow-up evaluates whether source BF16 normalization parameters retain
their effect when a 2.9B RWKV-7 checkpoint is stored as a complete grouped-U8
g32 runtime pack. The pack comparison changes only the codec of
`blocks.*.ln0`, `ln1`, `ln2`, `att.ln_x` and `ln_out` weights and biases.
The 196 dense entries include output normalization, which was outside the
earlier block-control inventory.

`protocol.json` binds both full artifacts, the checkpoint, native DLL, code
and the previously frozen 384-target windows. It was written after packing
and byte-level checks, before scoring either candidate. The primary estimate
is a paired difference between the two packs' equal-window mean NLL. Six
windows from three previously used text files give descriptive, source-
stratified bootstrap intervals only. Historical FP16, Q4_K and production
g32 records are secondary context, not fresh candidate runs.

## Reproduction

On the original Windows host with the checkpoint and DLL named in the
protocol, run from the repository root:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py prepare --out papers/research_2026/evidence/2026-11-24-packed-norm
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py run --out papers/research_2026/evidence/2026-11-24-packed-norm
```

The packer commands were:

```powershell
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1g-2.9b-20260526-ctx8192.pth --output _local_paper_studies/2026-11-24-packed-norm/legacy --pack-codec scale_u8_grouped --scale-group-size 32 --trinity-quality-preset legacy --pack-layout layer_grouped
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1g-2.9b-20260526-ctx8192.pth --output _local_paper_studies/2026-11-24-packed-norm/preserve_norm --pack-codec scale_u8_grouped --scale-group-size 32 --trinity-quality-preset preserve_norm --pack-layout layer_grouped
```

Both whole packs use the native grouped-U8 matrix path. Qualification uses
the engine's existing three-prompt, eight-token parity checks and unchanged
gates (minimum top-10 overlap 0.8, maximum KL 0.05, maximum state relative
L2 0.1). The diagnostic escape hatch is set only inside the isolated
qualification/teacher-forced scoring process. It does not issue an
unconditional certificate. A certificate is issued only when that candidate
passes every gate; only passing packs receive complete-request timings.
Timing uses three fresh processes per passing policy and records first and
repeated 16-token requests. The installed folder still includes the FP16
checkpoint used by the engine to construct its native layer plan.

To reanalyze the saved records without native inference, copy
`protocol.json`, `gate_*.json`, `quality_*.json` and
`request_preserve_norm_*.json` to a fresh directory and run:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py analyze --out tmp/packed-norm-analysis
```

The experiment does not add checkpoints or source corpora. Results remain
conditional on the selected windows and the tested local 2.9B checkpoint.
Task accuracy, a matched-memory comparison, other hosts and physical SSD
traffic are outside its scope.

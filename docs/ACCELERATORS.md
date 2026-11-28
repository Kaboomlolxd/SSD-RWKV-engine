# Accelerator support

The engine separates three concerns that are easy to conflate:

1. choosing a Torch device;
2. decoding a packed layer onto that device; and
3. running the RWKV recurrent kernels on that device.

Intel XPU and NVIDIA Albatross both use the shared pack provider. The NVIDIA
path has a built-in layer adapter and a Colab profiler. Its first NVIDIA
correctness and performance measurements are pending.

## Current status

| Platform | Status | Recommended path |
|---|---|---|
| Intel Arc discrete or Intel integrated GPU | Experimental, implemented | `--backend chatrwkv --device xpu --strategy "xpu bf16"` |
| NVIDIA | Experimental, implemented. CUDA validation pending | `--backend albatross --device cuda --mode streaming` with the [Albatross checkout](BACKENDS.md#nvidia-albatross) |
| AMD integrated GPU / APU | Planned | ROCm/HIP Torch path after an APU-capable wheel and driver matrix exist |
| Apple M-series | Planned | Torch MPS path; no Metal-specific engine code is wired yet |
| Snapdragon / ARM PCs | Planned | Architecture-neutral Torch CPU first, then QNN/ExecuTorch or an equivalent accelerator backend |
| `rwkv.cpp` on non-CPU accelerators | Not the current XPU path | Keep using `chatrwkv` for Intel XPU; SYCL/other native backends need separate work |

## NVIDIA CUDA / Albatross

The `faster3a_2607` bridge runs ordinary RWKV-7 attention and channel-mix
kernels on CUDA. Streaming supplies the current block through host memory and
keeps the global weights and recurrent state on the GPU. The first run builds
the upstream extensions. Use an L4 or A100 to exercise native FP16 WKV state.
A T4 can attempt `fp32io16`, which uses FP32 WKV state and FP16 activations.

The Colab notebook tests the streaming adapter first, then records unprofiled
throughput, storage reads, device allocations, and kernel/copy traces. The
warm/cold comparison uses the same pack and explicit offset-read path.
The optional upstream resident run supplies a same-checkpoint comparison.
[Set up Albatross](BACKENDS.md#nvidia-albatross) or [open Colab](https://colab.research.google.com/github/Kaboomlolxd/SSD-RWKV-engine/blob/main/bench/albatross_colab.ipynb).

## Intel Arc / XPU

The XPU path builds the model directly from the RWKV-7 pack and uses the
ChatRWKV library and tokenizer. Ordinary RWKV-7 does not need the original
`.pth` at runtime. Global tensors are loaded onto
XPU, streamed LUT2 layers are decoded with Torch indexing on XPU, and the
ordinary Torch RWKV-7 matmuls execute on XPU when the runtime passes the
matrix-capability probe. The CPU fused LUT GEMV is disabled for this device
because it converts activations to NumPy and would move the dominant
projections back to the host.

Both `streaming` and `resident` modes are supported for ordinary RWKV-7. In
resident mode the engine warms the skeleton into `model.z` before generation;
in streaming/partial mode the existing layer scheduler supplies the dense
layer tensors to the same Torch forward implementation. Grouped LUT2 codebooks
(including FP16-codebook, residual, and input-layout variants) use device-side
gathering as well.

This requires a Torch build with `torch.xpu` support and a working Intel GPU
driver. `torch.xpu.is_available()` is only the runtime/enumeration check; the
engine also runs a tiny synchronized matrix operation before selecting XPU for
model computation. If allocation/gather works but matrix engines do not, an
`--device xpu` request safely uses CPU model computation and keeps XPU
available for Trinity decode. Force that split explicitly with
`--trinity-decode-device xpu` when needed.

The local Arc 140V currently passes the BF16, FP16 and FP32 matrix probes with
Python 3.12.13, `torch==2.13.0+xpu`, and Windows driver 32.0.101.8991. The
July 2026 result that reported an allocator failure is historical and no
longer describes this environment. A 26 November resident-mode smoke loaded
the full 2.9B BF16 pack onto the XPU and produced the same 16 greedy token IDs
as the CPU ChatRWKV path. Across two warm requests, median decode throughput
was 10.45 tok/s on XPU and 3.06 tok/s on CPU; model load took 27.12 seconds
and XPU process RSS was about 8.23 GiB. The evidence is deliberately scoped
to one prompt, two measured requests and one host. Keep the CPU default for
small models unless a comparison on the target host shows a benefit. Full measurements
and artifact hashes are in
[`../bench/results/xpu_arc140v_rwkv7_20261126.json`](../bench/results/xpu_arc140v_rwkv7_20261126.json).

For the 2.9B result, resident mode read the pack at startup and kept the
weights in shared system memory during decode. The 16 GB shown for Arc is
part of system memory. In a separate strict streaming diagnostic, the same
pack kept 671 MB of model weights in `z` and read roughly 5.23 GB through the
provider per layer sweep. Removing redundant host copies cut the first
six-token request from 91.18 s to 25.07 s with matching IDs. Two subsequent
requests yielded a median of 0.29 decode tok/s. This is one before/after
observation and two warm samples after the change. Logical mmap reads can
come from the OS page cache; see the
[streaming record](../bench/results/xpu_arc140v_rwkv7_streaming_20261126.json)
for protocol and limits.

Example, using the local 2.9B BF16 pack and XPU environment:

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
& $python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
& $python -m app.cli --model '.\arc_xpu_2.9b_bf16.pack' `
  --backend chatrwkv --device xpu --strategy 'xpu bf16' `
  --mode resident --prompt 'Hello' --max-tokens 16
```

To keep most of the layers on the SSD, use the same pack with a fixed partial
profile. No additional weight files are needed:

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
$env:RWKV_CACHE_FORMAT = 'none'
& $python -m app.cli --model '.\arc_xpu_2.9b_bf16.pack' `
  --backend chatrwkv --device xpu --strategy 'xpu bf16' --mode partial `
  --residency-profile '.\deploy\rwkv7_2.9b_arc_partial12.json' `
  --decode-disk-cache 0 --prompt 'The weather today is' --max-tokens 16
```

The profile keeps 12 of 32 blocks and the globals on the Arc. Partial mode
reduced logical provider reads by about 37.5% in the local comparisons and
kept greedy IDs identical, using about **2.63 GB** of shared memory for
resident weights versus **0.67 GB** in streaming. Speed was workload
dependent: the two-token sample was faster in partial mode, while the
four-token comparison measured **10.67 s** partial versus **6.12 s** streaming.
The short profiles vary enough that partial mode should be treated as a
read-volume/RAM trade-off, not a general speed preset. Its model load also
takes longer. Weight figures exclude allocator overhead and the OS file
cache. Use `resident` if the full pack fits comfortably and speed is the
priority.

For ordinary dense streaming, Arc now tries one transfer for uncompressed
layer spans up to 192 MiB. This replaces many blocking tensor uploads with one
upload, while the tensor views keep the same dtype and shape. The cap covers
the measured 156 MiB layer in the 2.9B model. CUDA keeps a 32 MiB default cap
until its path has a matched timing comparison. Set
`RWKV_ACCELERATOR_RAW_SLAB=0` to disable the slab. Set it to `1` to remove
the size limit for an explicit experiment; this can temporarily keep a large
layer resident on the GPU. The change does not reduce SSD bytes or overlap
copies with compute. Layers above the device-specific default cap use the
per-tensor path.

The four-run [0.1B Arc comparison](../bench/results/profile_arc_raw_slab_ab_off_20261126.json)
and [slab comparison](../bench/results/profile_arc_raw_slab_ab_on_20261126.json)
returned identical greedy IDs. The median two-token wall time was 0.368 s
without the slab and 0.268 s with it; median decode time was 0.227 s and
0.153 s. A deep trace counted 1,197 versus 39 `zeEventHostSynchronize`
events and 1,283 versus 125 device copies.

The new [2.9B integrated profile A/B](../bench/README.md#local-29b-profiling-findings)
also returned identical output across four requests per setting. One full
layer upload reduced the profiled host-to-device copy count from 2,116 to 64;
median HTTP time changed from 4.04 s to 1.94 s for one output token. Peak XPU
allocation increased by about 156 MiB. This A/B was sequential rather than
interleaved, so keep the short-run result provisional. The slab still copies
the same logical weights and does not overlap transfer with compute or use
direct storage access.

Dense CPU streaming layers of at least 64 MiB now reuse one writable host
span as well. This avoids allocating a new layer-sized bytearray on each
prefill/decode sweep; CPU execution is synchronous and the streamed layer is
released before the next span is read. The [2.9B CPU profile](../bench/results/profile_system_cpu_2.9b_reuse_span_v1_20261126.json)
had the same output before and after reuse; its four-request median changed
from 3.64 s to 2.04 s and median layer-read timing from 1.28 s to 0.32 s.
The persistent span is bounded to 256 MiB. Set
`RWKV_CPU_REUSE_HOST_SPAN=0` to disable it. Small layers below 64 MiB keep
the previous allocation path.

`trinity_decode_device: xpu` can be set in a config file when explicit decode
placement is useful. `RWKV_TRINITY_XPU_AUTO=1` and
`RWKV_TRINITY_DECODE_DEVICE=xpu` select the historical CPU-compute/XPU-decode
split; ordinary RWKV-7 model computation now also runs on XPU when its matrix
probe passes.

The qkv/DEA DeepEmbed contract is intentionally rejected on XPU for now. Its
sidecar-backed lookup and variant-specific kernels need an accelerator-aware
implementation. RWKV7a-v1 remains on the ordinary Torch skeleton path, but it
still needs a real Arc parity run before it should be considered production
ready.

## Roadmap

### AMD integrated graphics and APUs

1. Establish the supported ROCm-on-APU combinations, including the minimum
   Linux kernel, ROCm, and Torch versions and whether Windows support is viable.
2. Map the device to Torch's ROCm `cuda` namespace without assuming a discrete
   GPU or a large VRAM pool.
3. Reuse the dense LUT2-on-device path, then add HIP kernels only where Torch
   indexing/matmul is measurably insufficient.
4. Add UMA-aware residency limits: decoded layer bytes, recurrent state, and
   operating-system page cache must share system memory.
5. Run parity and sustained-throughput tests on at least one Ryzen APU and one
   Radeon integrated device before enabling automatic selection.

### Apple M-series

1. Add an explicit MPS capability probe and device validation rather than
   treating every `mps` string as available.
2. Audit bfloat16, float16, `index_select`/gather, layer norm, recurrent state
   updates, and vocabulary-head matmul on MPS. Use float16 or float32 where an
   operator lacks bfloat16 support.
3. Replace CUDA-only staging assumptions with a backend-neutral asynchronous
   transfer interface; MPS uses unified memory but still has synchronization
   costs.
4. Verify grouped LUT2 and RWKV7a-v1 parity, then add MPS hardware tests.

### Snapdragon and other ARM systems

1. Keep pack parsing, alignment, manifests, and dense Torch forward free of
   x86-specific assumptions; validate the CPU path on Windows ARM and Linux
   ARM64 first.
2. Add a capability-based backend interface for QNN, ExecuTorch, or another
   supported Snapdragon runtime instead of making the engine depend on one
   vendor SDK.
3. Define how recurrent state and layer streaming cross the CPU/NPU boundary,
   including copy cost, quantized operator coverage, and tokenizer placement.
4. Add ARM64 CI and a real Snapdragon device before advertising acceleration.

## GPU-gated problems to track

- **Binary availability:** Torch XPU, ROCm-on-APU, MPS, and Snapdragon runtimes
  have different Python/version/driver matrices. A device string alone is not
  proof that kernels are available.
- **Operator coverage:** grouped gather, residual repair, layer norm, state
  updates, BF16/FP16 conversion, and vocabulary-head matmul must all remain on
  the accelerator. Unsupported operators can create hidden host fallbacks.
- **Packed kernels:** the CPU fused LUT GEMV is not a GPU implementation. A
  native XPU/HIP/Metal LUT GEMV or a better dense materialization policy may be
  needed for larger models and low-memory modes.
- **UMA pressure:** integrated GPUs draw from system memory. Decoded layers,
  `model.z`, recurrent state, Torch allocator pools, and SSD page cache compete
  for the same budget; discrete-GPU VRAM heuristics are unsafe.
- **Overlap:** the provider currently uses blocking transfers. Asynchronous
  SSD-to-device overlap needs an end-to-end design with copy and compute
  events, including safe ownership of buffers on each device.
- **Custom RWKV kernels:** the vendored ChatRWKV kernels are pure Torch on the
  XPU skeleton, but optimized CUDA/Triton/Flash-style kernels are not portable
  automatically. Fused kernels need per-backend implementations and parity
  tests.
- **DeepEmbed:** qkv/DEA sidecar lookup, context-indexed tables, and variant
  adapters need device kernels or an explicit CPU placement policy.
- **Native backends:** rwkv.cpp currently exposes CPU/CUDA/Metal/BLAS-oriented
  paths, not a Python-wired XPU path. A future SYCL/HIP/Metal integration must
  preserve the pack-backed layer streaming contract rather than silently
  reverting to CPU.
- **Thermal and power behavior:** integrated GPUs can share package power with
  the CPU. Throughput comparisons need sustained runs, temperature, and power
  telemetry rather than one short token burst.

The next Arc gate is sustained profiling with physical disk counters at
several residency budgets. A smaller pack needs its own quality check and a
device kernel that can consume it efficiently. Reuse the capability probes and
grouped LUT checks when qualifying another device.

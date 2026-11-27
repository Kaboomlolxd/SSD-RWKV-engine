# RWKV SSD Inference Engine

[![License: SSD-RWKV Engine 1.0](https://img.shields.io/badge/license-SSD--RWKV%20Engine%201.0-blue)](LICENSE)

RWKV SSD is an inference engine for recurrent models whose large per-layer
weights can be stored on SSD and loaded through a bounded, instrumented
provider during decode. Recurrent state stays resident; the runtime handles
pack layout, reads, prefetch, staging, residency tiers, native kernels, and
backend dispatch.

The project is CPU-first. The default real-CPU backend is `rwkvcpp` (rwkv.cpp
GGML); `chatrwkv` is the compatibility/reference path for RWKV-7 PyTorch and
DeepEmbed variants. Experimental Intel Arc XPU compute is available through
`chatrwkv` for ordinary RWKV-7 packs. Synthetic packs provide the
dependency-light correctness golden path. CUDA, GDS, MPS, and Albatross remain
hardware-gated and are not certified by the local release gate.

## Current release posture

The current source-backed recommendation is in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md). In brief:

- FP16/BF16 resident inference is the quality and speed reference.
- The default product workflow is to import an operator-supplied model with
  [`docs/MODEL_IMPORT.md`](docs/MODEL_IMPORT.md), then run preflight on the
  generated pack. The compact grouped-U8 profile is available, but its
  manifest-bound certificate is scoped to the exact qualified artifact and
  short smoke; longer held-out quality qualification remains open.
- The old all-LUT2 2.9B pack was removed after its application-quality gate
  failed; historical benchmark results remain available in the archive.
- rwkv.cpp resident FP16 and provider-backed paths are usable for CPU
  experiments. The provider bridge uses a weight-stationary synchronization by
  default; set `RWKVCPP_SYNC_EVERY_TOKEN=1` only for strict upload diagnostics.

The full evaluation and remediation record is
[`docs/ENGINE_EVALUATION_REPORT.md`](docs/ENGINE_EVALUATION_REPORT.md).

The current CPU continuation has measured, opt-in-safe fast paths rather than
stacked headline multipliers: grouped-U8 decode is **5.05×** faster and grouped
LUT2 decode **4.63×** faster in focused A/B probes; DeepEmbed sidecar lookup is
approximately **19×–1,202×** faster depending on access pattern; and the
shared-layer DeepEmbed reference batch path is **1.17×** faster with **50% fewer
layer loads** in the maintained two-session probe. Native sequence prefill
reuses its scratch buffers, uninterrupted generation elides intermediate state
publication, and whole-pack zstd is available for cold storage but remains
opt-in because raw mmap is faster on hot reads. Run
`bench/bench_cpu_optimizations.py` for the focused probes.

## Quick start

Install the runtime and development checks:

```bash
python -m pip install -e ".[dev]"
```

Try the CPU command line with a tiny synthetic pack. This verifies the installation without requiring real model files:

```powershell
python -m rwkv_ssd.tools.make_synthetic_pack --output .\demo_pack
python -m app.cli --model .\demo_pack --backend synthetic --mode resident --prompt "Hello" --max-tokens 16
```

For real model development, start with the **0.01B RWKV-7 checkpoint**.
The [local checkpoint guide](docs/MODEL_IMPORT.md#local-development-with-one-pack)
lists the three checkpoints kept in the development workspace. A fresh clone
doesn't include their weights; point the command at your local checkpoint.
From the repository root:

```powershell
git submodule update --init -- test_model/ChatRWKV
$checkpoint = '.\test_model\rwkv7-g1d-0.01b-bench.pth'
$pack = '.\rwkv7-0.01b.pack'
rwkv-ssd-pack --input $checkpoint --output $pack --model-family rwkv7 --pack-codec none
rwkv-ssd doctor --pack $pack --checkpoint $checkpoint
```

Doctor reports the host CPU and RAM, pack integrity, and backend files it can find. It recommends `rwkvcpp` when its native library and matching GGML model are available. That is the faster native CPU path. Ordinary RWKV-7 can stream directly from the pack through ChatRWKV. CPU resident reference runs still need the original checkpoint. Doctor never changes the backend selection for you.

Run one prompt from the terminal:

```powershell
rwkv-ssd --model $pack --backend chatrwkv `
  --mode streaming --decode-disk-cache 0 --prompt "Hello" --max-tokens 32
```

Keep the checkpoint and generate one pack at a time. An old pack directory
containing only a manifest and metadata needs its weights rebuilt. Setting
`--decode-disk-cache 0` prevents this run from writing decoded layers to disk.

Omit `--prompt` and `--max-tokens` from the command above to start an
interactive chat in a terminal. Use `--prompt-file PATH` for a one-shot prompt
from a UTF-8 text file. For scripts, pass `--prompt` or `--prompt-file`.

### Local browser chat

After building the small pack above, copy
[`rwkv-ssd.example.yaml`](rwkv-ssd.example.yaml) to `rwkv-ssd.yaml` in the
repository root. Adjust the paths if your files live elsewhere, then run:

```powershell
Copy-Item -LiteralPath .\rwkv-ssd.example.yaml -Destination .\rwkv-ssd.yaml
./run-rwkv-ssd.ps1
```

The script starts the service on `127.0.0.1` and opens the browser. You can also run `rwkv-ssd-serve --config rwkv-ssd.yaml --open-browser` from a terminal. The OpenAI-compatible API remains available at `/v1/chat/completions`. If you configure an API key, enter it in the browser's Connection section for that session.

Use `--mode streaming` when the full model does not fit comfortably in RAM. Cache, residency, codec, and I/O tuning lives in the advanced notes in [`docs/PRESETS.md`](docs/PRESETS.md), [`docs/BACKENDS.md`](docs/BACKENDS.md), and [`docs/MODEL_IMPORT.md`](docs/MODEL_IMPORT.md).

### Intel Arc GPU

For ordinary RWKV-7, install a [PyTorch build with Intel XPU support](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
and select `chatrwkv` explicitly. The example uses the 2.9B BF16 pack from the
local Arc 140V benchmark. Replace its path with your own prepared pack:

```powershell
$python = '.\.venv-xpu\Scripts\python.exe'
& $python -m app.cli --model '.\arc_xpu_2.9b_bf16.pack' `
  --backend chatrwkv --device xpu --strategy 'xpu bf16' `
  --mode resident --prompt 'Hello' --max-tokens 32
```

`resident` reads the pack at startup and keeps the model in the Arc's shared
system memory for decode. Use `--mode streaming` when that memory is needed by
other work; streamed mode makes more SSD and staging work part of each token
and can be much slower. The 2.9B BF16 comparison measured 10.45 tokens/s on
Arc versus 3.06 on CPU in resident mode; strict Arc streaming of that pack
was about 0.29 tokens/s in two warm requests. A follow-up with the same pack
kept 12 of its 32 blocks resident and reached 0.55 tokens/s while streaming
the remaining blocks. The [partial profile command](docs/ACCELERATORS.md#intel-arc--xpu)
uses the existing pack without a decoded disk cache. The XPU path remains
experimental and has not passed the full release quality and thermal gates. See
[`docs/ACCELERATORS.md`](docs/ACCELERATORS.md) for its limits and the latest
local comparison.

## Where to read next

For the directory map and cleanup policy, see [`REPO_LAYOUT.md`](REPO_LAYOUT.md)
and [`docs/REPO_HYGIENE.md`](docs/REPO_HYGIENE.md).

| Question | Document |
|---|---|
| What is supported now? | [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) |
| How do I import and prepare a model? | [`docs/MODEL_IMPORT.md`](docs/MODEL_IMPORT.md) |
| What is the full path/readiness audit? | [`docs/REPOSITORY_AUDIT.md`](docs/REPOSITORY_AUDIT.md) |
| How do I choose RAM/speed tiers? | [`docs/PRESETS.md`](docs/PRESETS.md) |
| Which backend should I use? | [`docs/BACKENDS.md`](docs/BACKENDS.md) |
| How does pack streaming work? | [`docs/V1_STREAMING.md`](docs/V1_STREAMING.md) and [`docs/SSD_STREAMING_FRONTIER.md`](docs/SSD_STREAMING_FRONTIER.md) |
| How do I run and report benchmarks? | [`bench/README.md`](bench/README.md) and [`bench/RESULTS.md`](bench/RESULTS.md) |
| How do I run local HTTP serving? | [`docs/HTTP_SERVING.md`](docs/HTTP_SERVING.md) |
| What is hardware-gated? | [`docs/ACCELERATORS.md`](docs/ACCELERATORS.md) |
| What remains open? | [`docs/GOALS_AND_MILESTONES.md`](docs/GOALS_AND_MILESTONES.md) and [`docs/IDEAS.md`](docs/IDEAS.md) |

## Repository layout

| Path | Purpose |
|---|---|
| [`rwkv_ssd/`](rwkv_ssd/) | Engine runtime, providers, codecs, backends, native loader, and tools |
| [`app/`](app/) | CLI and local HTTP serving surface |
| [`bench/`](bench/) | Active benchmark scripts and checked-in result metadata |
| [`tests/`](tests/) | Regression tests plus opt-in real-model/backend gates |
| [`deploy/`](deploy/) | Example deployment configuration and residency profiles |
| [`docs/`](docs/) | Current status, contracts, runbooks, research, and roadmap |
| [`archive/`](archive/) | Superseded plans, legacy benches, and historical experiments |
| [`backends/rwkvcpp_ref/`](backends/rwkvcpp_ref/) | Vendored rwkv.cpp source and build instructions |
| Operator model directories | Supply checkpoints/packs outside the source tree; large payloads are intentionally not versioned |

See [`REPO_LAYOUT.md`](REPO_LAYOUT.md) for the compact file map and
[`archive/README.md`](archive/README.md) for the archive policy.

## Research archive

The [technical reports, drafts and saved results](papers/README.md) document
earlier CPU serving, deployment and precision experiments. Journal submission
is no longer planned. The [reproduction guide](papers/research_2026/REPRODUCE.md)
distinguishes saved result analysis from reruns that need rebuilt model files.

## Validation

The latest unrestricted local CPU validation passed **600 tests**, with 18
skipped. The GitHub software selection passed **564 tests**, with 13 skipped
and 18 deselected. The gates include manifest path-security,
quality-certificate, preflight, serving, and incremental-stream tests. These
results cover the local CPU/native environment only; they do not certify CUDA
or another accelerator.

Headline throughput numbers must identify the checkpoint, pack, backend, tier,
thread count, warm/cold state, and whether prompt prefill is included. See
[`bench/RESULTS.md`](bench/RESULTS.md) before adding new numbers.

## License

First-party software is licensed under the [SSD-RWKV Engine License 1.0](LICENSE),
derived from Apache License 2.0 with an added network attribution requirement
in Section 10. **Commercial use, including selling API access, is allowed
subject to the license conditions.**

If you provide a network service using this engine or a modified version,
you must credit **Jincheng Shen (Kaboomlolxd)** and make the applicable
[NOTICE](NOTICE) attribution and license text readily accessible to service
users, even when you do not distribute the engine. See
[licensing and API attribution examples](docs/LICENSING.md).

This is a custom license, not the unmodified Apache-2.0 license. Its SPDX
identifier is `LicenseRef-SSD-RWKV-Engine-1.0`; it is not an OSI-approved
license.

The repository includes third-party source and submodules with their own
licenses. Those terms remain applicable to the corresponding third-party
components. Manuscripts and evidence with separate license notices retain
those terms.

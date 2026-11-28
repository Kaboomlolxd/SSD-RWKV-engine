# Model import and preparation

The supported distribution workflow is RWKV-specific:

```text
source checkpoint or HF directory/repository
        -> rwkv-ssd-pack
        -> self-contained runtime pack
        -> preflight
        -> rwkv-ssd / rwkv-ssd-serve
```

Model weights, generated packs, tokenizer files, and converted GGML files are
operator-supplied artifacts. They are intentionally not included in the
source distribution or Python wheel. The local examples below assume you have
the corresponding checkpoints; otherwise replace the paths with your own.

## Install the importer

For local PyTorch/RWKV inputs, the base package is sufficient. For Hugging Face
repository downloads, install the optional Hub dependency:

```powershell
python -m pip install -e ".[hf]"
```

The installed `rwkv-ssd-pack` command is equivalent to
`python -m rwkv_ssd.tools.pack_runtime`.

## Local development with one pack

The local development workspace keeps three original RWKV-7 checkpoints in
`test_model/`. Use the smallest one that covers the work:

| Checkpoint | Approximate size | Use |
|---|---:|---|
| `rwkv7-g1d-0.01b-bench.pth` | 78 MiB | Real model smoke checks and quick iteration |
| `rwkv7-g1d-0.1b-20260129-ctx8192.pth` | 365 MiB | Reference comparisons and serving experiments |
| `rwkv7-g1g-2.9b-20260526-ctx8192.pth` | 5.49 GiB | Large model memory and throughput work |

Follow the [quick start](../README.md#quick-start) to build a dense 0.01B pack.
To switch models, change `--input` and give `--output` a fresh directory ending
in `.pack` (for example `.\rwkv7-0.1b.pack`). Change the pack path in the YAML
if using the browser launcher. Use the same checkpoint for `--checkpoint`
when running a checkpoint-backed reference. Build a matching GGML conversion
if you want to use rwkv.cpp with a converted model.

A pack includes a separate weight payload. On 26 November 2026 the local
GGML conversions, older pack weights and bulky study data were removed.
Some old directories still contain manifests, metrics or certificates;
prepare a new pack before running inference. Choose a fresh output directory
so old experiment metadata cannot be mistaken for evidence about your new
pack.

Keep `--decode-disk-cache 0` for space-constrained runs (or
`decode_disk_cache: "0"` in YAML). That prevents new `.decode_cache/` layer
files; caching in RAM is configured separately. You can remove a generated
pack and its cache when it is no longer in use, while keeping the source
checkpoint and any small benchmark records you want to retain.

## Supported packed architectures

The importer detects tensor naming conventions by default. The maintained
packed runtime is RWKV-focused:

| Family | Input preparation | Runtime path | Boundary |
|---|---|---|---|
| RWKV-5/6/7 | `.pth`, `.pt`, or safetensors | `chatrwkv` reference; `rwkvcpp` when a matching GGML model/native build is supplied | RWKV-7 streaming is the qualified reference path; other versions need their own qualification |
| Ordinary RWKV-7 on NVIDIA | Raw, layer-grouped runtime pack for the initial evaluation | `albatross` with the pinned external CUDA kernels | Experimental. The built-in adapter expects attention head size 64 and its CUDA qualification is pending |
An unsupported or ambiguous architecture remains `unknown` and fails
preflight. Do not force an unrelated family to make a pack appear valid.

## Local model directory or checkpoint

For an HF directory, copy the config, tokenizer, and generation metadata into
the resulting pack so the runtime does not need the original directory:

```powershell
rwkv-ssd-pack `
  --input C:\models\my-model `
  --output C:\prepared\my-model.pack `
  --model-family auto `
  --pack-layout layer_grouped `
  --copy-hf-metadata
```

For a single RWKV checkpoint, use the same command. Supply the checkpoint to
preflight when you want it to compare the source identity against the pack:

```powershell
rwkv-ssd-pack `
  --input C:\models\rwkv-model.pth `
  --output C:\prepared\rwkv-model.pack `
  --model-family auto `
  --pack-layout layer_grouped

rwkv-ssd-preflight `
  --pack C:\prepared\rwkv-model.pack `
  --backend chatrwkv `
  --checkpoint C:\models\rwkv-model.pth
```

Use `--model-family` only for a verified RWKV checkpoint with a non-standard
naming scheme.

## Hugging Face repository ID

The importer can download the selected weights and the small config/tokenizer
bundle into the local HF cache before writing the pack:

```powershell
rwkv-ssd-pack `
  --hf-repo org/model-name `
  --output C:\prepared\model-name.pack `
  --model-family auto `
  --pack-layout layer_grouped `
  --copy-hf-metadata
```

The output is portable after creation. The input repository is not contacted
by the runtime when the copied metadata is sufficient; use the pack's
`manifest.json` and `meta.json` as the identity record.

## Compact codecs and quality gates

Start with `--pack-codec none` (the default) when establishing parity. A
compact codec is a separate model qualification decision:

```powershell
rwkv-ssd-pack `
  --input C:\models\rwkv-model.pth `
  --output C:\prepared\rwkv-model-u8.pack `
  --model-family rwkv7 `
  --pack-codec scale_u8_grouped `
  --scale-group-size 32 `
  --pack-layout layer_grouped

rwkv-ssd-preflight `
  --pack C:\prepared\rwkv-model-u8.pack `
  --backend chatrwkv `
  --checkpoint C:\models\rwkv-model.pth
```

Structural verification is not a quality certificate. For a lossy real-model
pack, compare against the resident reference using the declared prompts,
tokenizer, checkpoint hash, and generation length, then issue and verify a
manifest-bound `quality_certificate.json`. A codec that has not passed that
process remains an experiment regardless of its storage ratio or speed.

## Run the prepared pack

Self-contained RWKV packs can run without the source checkpoint:

```powershell
rwkv-ssd `
  --model C:\prepared\my-model.pack `
  --backend rwkvcpp `
  --mode streaming `
  --prompt "Hello" `
  --max-tokens 32
```

For ordinary RWKV-7, the ChatRWKV skeleton reads the runtime pack directly in
streaming and partial modes, and also in resident mode on Intel Arc. These
modes still need the ChatRWKV library and its tokenizer. CPU resident
ChatRWKV, legacy models, and DeepEmbed continue to use the original checkpoint.
See [backend prerequisites](BACKENDS.md) for the native rwkv.cpp options.

### Prepare a pack for NVIDIA Albatross

Use an ordinary RWKV-7 checkpoint. The Colab notebook builds and verifies
the same kind of pack automatically for its pinned 0.1B and 2.9B models.

```bash
python -m rwkv_ssd.tools.pack_runtime \
  --input /path/to/rwkv7.pth --output ./rwkv7-cuda.pack \
  --model-family rwkv7 --pack-layout layer_grouped --pack-codec none
python -m rwkv_ssd.tools.verify_pack ./rwkv7-cuda.pack
```

Pass the pack directory as `--model` when launching the built-in
`albatross` backend. It gets the RWKV vocabulary from the upstream checkout.
The original checkpoint is needed for building the pack or for the optional
upstream resident benchmark. See the [CUDA toolchain and launch command](BACKENDS.md#nvidia-albatross).

## Reproducibility checklist

Keep the following beside any deployed pack or release record:

1. `manifest.json`, `meta.json`, and the pack hash;
2. source checkpoint or HF revision hash;
3. tokenizer/config hashes when they are not copied into the pack;
4. selected backend, native library/submodule revision, device, and thread
   settings;
5. the exact preflight result and quality certificate, if the pack is lossy.

This keeps the repository small while making an operator-created model pack
auditable and repeatable.

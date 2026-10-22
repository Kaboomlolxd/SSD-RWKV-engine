# Reproducing the report and precision paper

## Artifact layout and scope

The release candidate is prepared locally under `release/2026-10-22/`. The evidence ZIP has:

- `recorded/`: original JSON measurements and protocol records. Reruns never write here.
- `native/`: copies of the research scripts with repository/model path overrides. Reruns write their evidence and temporary states under this tree.
- `analysis/`: summaries recomputed from the recorded per-target data.
- `analyze_evidence.py`: offline NumPy analysis, with explicit window-identity checks.
- `provenance.json` and `SHA256SUMS.txt`: source/copy hashes and documented adaptations.
- `LICENSE-engine-and-scripts.txt`: existing PolyForm Noncommercial terms. A different license for new scripts has not been approved.

The package excludes checkpoint weights, generated weight packs, DLLs, complete downloaded corpora, state snapshots and literature full text. Token IDs describe the small selected windows and do not grant rights to the source corpora. Source links and their original rights still apply. No DOI or arXiv ID has been assigned. These are release candidates until publication and license metadata are completed.

## Offline reanalysis

Use Python and NumPy. The recorded environment is Python 3.14.3 and PyTorch 2.13.0+cpu; PyTorch is unnecessary for this step. From the extracted artifact root:

```powershell
python analyze_evidence.py
```

This recomputes per-window means from 128 per-target rows, treatment deltas, paired 5,000-resample percentile intervals and family counts. It checks target position sequences, matching dataset/window IDs, stored token hashes, agreement with reported loss means/intervals and the recorded continuation exactness flags. It does not execute inference, rerun native measurements or prove the source measurements correct.

To regenerate the vector figure, install ReportLab if needed and run:

```powershell
python make_figure.py analysis/recomputed_summary.json figures/control_precision.pdf
```

## Engine and environment

Use a separate checkout at engine revision `8ded4aa7f491843831dd750d1592cdcb5859aa38`. Preserve your own working tree. Obtain source from https://github.com/Kaboomlolxd/SSD-RWKV-engine and follow that revision's dependency instructions. The measurements used Windows 11, Intel Core Ultra 7 258V, Python 3.14.3, PyTorch 2.13.0+cpu, OMP/MKL/RWKV threads 4/4/1 and seed 20261021. Hardware/library changes can affect timing and floating-point behavior. The scripts enforce the recorded thread settings before computation.

Set `RWKV_RESEARCH_REPO` to the separate checkout. Optional overrides are `RWKV_RESEARCH_CKPT`, `RWKV_RESEARCH_FP16`, `RWKV_RESEARCH_GROUPED_PACK` and `RWKV_RESEARCH_DENSE_PACK`. Each expects an existing absolute path. Defaults match the filenames below under the checkout's `test_model/` directory. Native reruns write only to `native/`, although the engine may create its normal native-kernel build cache. Review the engine's build behavior if using a read-only checkout.

## Inputs and identity

| Input | Bytes | SHA-256 |
| --- | ---: | --- |
| Source checkpoint | 382,223,725 | `e10d7b1930c2644c5c6b194444774d6d82ec8212a78763493149de09aac7d83f` |
| Converted FP16 model | 382,437,228 | `f4d9f86ead5af46e3b5e348f8655096f18351ed8a80e014c6305c4a611b047f5` |
| Tokenizer vocabulary | 1,159,262 | `8324476023347dec2964625ccb2075c864d250a9c6d9a74f36daba628de8c008` |
| Native CPU library | 1,408,743 | `c0ea0bdcd747a412a555f443dd4232d833171adb1d3d2fda8d99b33cf3dd5213` |
| Packed CPU kernel library | 105,093 | `e75b54cacb87e2cdaf1eaa0966ff2141bca96ef1c60f57bd6e6e23277d943b74` |

Checkpoint source: https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth . The repository card declares Apache-2.0. The SHA-256, rather than the mutable `main` URL, fixes the measured input. No weights are redistributed. The 382 MB download is optional and unnecessary for offline reanalysis.

Build the native backend using the measured revision's `docs/BACKENDS.md`. From the engine checkout:

```powershell
cmake -S backends/rwkvcpp_ref -B backends/rwkvcpp_ref/build
cmake --build backends/rwkvcpp_ref/build --config Release
python backends/rwkvcpp_ref/python/convert_pytorch_to_ggml.py C:/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth C:/models/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin FP16
```

Set `RWKVCPP_DLL` when the built library is not in the engine's default search path. A new compiler can produce a different DLL hash. The included manifest records the original library and tokenizer identities. Packed-kernel experiments use `RWKV_LUT_KERNEL=c`; follow the engine's native-kernel compiler requirements. No prebuilt binaries are supplied.

## Runtime packs for the systems appendices

The precision paper, text LUT evaluation, isolated codec/reuse studies and state studies do not require runtime weight packs. The shared-session experiment needs a dense pack. The initial layer-promotion replay reads an existing grouped-U8 pack as encoded data, without executing it as a quality-qualified model. Its old directory name contains `trinity_grouped`, but its codec is grouped U8, group size 256.

From the engine checkout, the recorded pack configuration can be rebuilt into new output directories:

```powershell
python -m rwkv_ssd.tools.pack_runtime --input C:/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth --output C:/prepared/research-dense --model-family rwkv7 --pack-codec none --pack-layout default --trinity-codebook groupwise_kmeans_residual --trinity-group-size 128 --trinity-quality-preset native_safe --scale-group-size 64
python -m rwkv_ssd.tools.pack_runtime --input C:/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth --output C:/prepared/research-grouped --model-family rwkv7 --pack-codec scale_u8_grouped --pack-layout layer_grouped --trinity-codebook groupwise_kmeans_residual --trinity-group-size 128 --trinity-quality-preset native_safe --scale-group-size 256
```

These reconstruction commands were derived from the recorded manifests and have not been executed in a clean environment during this revision. Verify payload hashes before interpreting a rerun as the same input. The artifact contains sanitized copies of the complete manifests and records the original manifest digests separately. Sanitization changes only the private source-checkpoint path, so sanitized manifest digests differ. Rebuilt metadata can also differ due to input paths. No certificate gate should be disabled.

| Pack | Manifest SHA-256, original | Payload SHA-256 |
| --- | --- | --- |
| Dense | `d4b3adbfc47c8de86c479a3c8a9cb8ce1d49780d289e995c4620e3d5320eb634` | `c1c6a395fd89c828782a325254c81b095635567a0299a4a93c887e260c81f603` |
| Grouped U8 | `a88625ee4dd6bbaa560075596d102ec443998f5b30d4fa48c60c84d349745db6` | `7a8045d04d71df792c6c79a11893fbfe8a5400d12b3d287f2d1dba5e772ff7fa` |

## Native study commands

Run from the extracted artifact root, sequentially on an idle host, with the engine's Python environment. Save prior rerun outputs if needed; only the `native/` copy is overwritten.

```powershell
$env:RWKV_RESEARCH_REPO = 'C:/path/to/engine-checkout'
$env:RWKV_RESEARCH_CKPT = 'C:/models/rwkv7-g1d-0.1b-20260129-ctx8192.pth'
$env:RWKV_RESEARCH_FP16 = 'C:/models/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin'
$env:RWKV_RESEARCH_DENSE_PACK = 'C:/prepared/research-dense'
$env:RWKV_RESEARCH_GROUPED_PACK = 'C:/prepared/research-grouped'

# Precision and model-level LUT results
python native/round2/experiments/quality_research.py families
python native/round2/experiments/quality_research.py corpus
python native/round2/experiments/quality_research.py control_factorial
python native/round3/experiments/replication.py

# Appendix A, matched random-input LUT comparison
python native/experiments/paired_lut_quality.py

# Appendix B, packed/reuse timing
python native/experiments/run_studies.py codecs
python native/round2/experiments/systems_research.py reuse

# Appendix C, shared sessions
python native/round2/experiments/systems_research.py batching

# Appendix D, generate DAGs before testing continuation
python native/experiments/run_studies.py states
python native/round2/experiments/systems_research.py continuation

# Appendix E, layer replay and heterogeneous matrix replay
python native/experiments/run_studies.py promotion
python native/round2/experiments/systems_research.py promotion
```

The matrix-promotion follow-up reads the preceding reuse timings. The continuation follow-up selects the latest complete state-DAG run in `native/tmp/`. Neither requires original state snapshots. The native corpus script downloads only two small files if absent, with a 2 MB cap per file, and now requires their recorded hashes to match before evaluation.

| Dataset | URL | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| WikiText-2 preprocessed test | https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt | 1,256,449 | `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0` |
| Penn Treebank preprocessed test | https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt | 449,945 | `dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0` |

## Source map

Pack definitions and codecs: `rwkv_ssd/runtime/manifest.py`, `pack_codec.py`, `trinity_codec.py`, `trinity_codebook.py`, `pack_overlay.py`.

Execution and memory: `weight_provider.py`, `lut_gemm_fused.py`, `rwkv7_linear.py`, `ggml_weight_bridge.py`, `scheduler.py`, `prefetch.py`, `promotion_planner.py` in the same runtime directory. Backend integration is in `rwkv_ssd/backends/rwkvcpp.py` and `rwkv7_forward.py`.

State: `rwkv_ssd/runtime/state_delta_dag.py`, `state_parking.py`, `state_cache.py`.

Design/status: `ENGINE.md`, `docs/V1_STREAMING.md`, `docs/SSD_STREAMING_FRONTIER.md`, `docs/PROJECT_STATUS.md`, `docs/OPPORTUNITY_ATLAS.md`, `docs/REPOSITORY_AUDIT.md`. Current source status may differ from the measured revision; use that revision for native reproduction.

## What this revision actually ran

This revision reran the saved-evidence analysis, regenerated the figures, compiled the two PDFs, and compiled the extracted arXiv source bundles independently. It did not rerun the native model studies or download weights. Exact recorded loss means and intervals agree with per-target reanalysis. The broader limitations in the manuscripts still apply.

## Rights for the manuscripts

The two current manuscripts, their editable source, and author-created figures are licensed under CC BY 4.0. See `LICENSE-manuscripts.txt` in the manuscript package. The engine and research scripts retain PolyForm Noncommercial 1.0.0. Raw evidence and third-party inputs are not silently covered by the manuscript license.

# Reproducing the combined paper

## After the local storage cleanup

Use saved JSON and analysis scripts when you only need to inspect a result.
The [same-process HTTP audit](evidence/2026-11-25-http-queue-control/README.md)
and the [matched-budget offline checker](evidence/2026-11-24-matched-budget/README.md)
are examples that read the saved evidence without loading model weights.

For live reruns, the development workspace retains three original `.pth`
files, listed in the [model import guide](../../docs/MODEL_IMPORT.md#local-development-with-one-pack).
The earlier GGML files, runtime pack weights, and bulk study weights,
reference arrays and snapshots under `_local_paper_studies/` were removed.
Paths, hashes and commands below identify the original inputs and outputs.
Rebuild the required artifacts in a fresh directory, obtain any other
checkpoints required by the specific protocol, and compare rebuilt inputs
against the recorded hashes before calling a run an exact reproduction.

## Manuscript hierarchy and artifact layout

`sources/main_technical_report.md` is the primary manuscript. It combines
the precision and engine studies in one paper. Appendix A gives additional
precision analysis, Appendix B summarizes supplemental systems results, and
Appendix C maps results to their evidence. The earlier precision manuscript
is a retained working note. Papers 1 through 4 and BlockPack remain design
notes whose scenario outputs are excluded from the measured results.

The combined paper includes all four earlier research plots, three later
measurement plots and the engine diagram. References come after the
appendices. The figure inventory is in `figures/README.md`.

The ZIPs under `release/2026-10-22/` are an earlier snapshot. They do not
contain the 30 October experiments or current manuscript edits. Prepare and
audit a new package before using it for submission. The older evidence ZIP has:

- `recorded/`: original JSON measurements and protocol records. Reruns never write here.
- `native/`: copies of the research scripts with repository/model path overrides. Reruns write their evidence and temporary states under this tree.
- `analysis/`: summaries recomputed from the recorded per-target data.
- `analyze_evidence.py`: offline NumPy analysis, with explicit window-identity checks.
- `provenance.json` and `SHA256SUMS.txt`: source/copy hashes and documented adaptations.
- `LICENSE-engine-and-scripts.txt`: software terms accompanying that prepared snapshot; older packages use PolyForm Noncommercial. New packages include the current root software license and `NOTICE`.
- `LICENSE-evidence.txt`: scoped rights for author-created records and derived analysis outputs. Third-party inputs retain their original rights.

The package excludes checkpoint weights, generated weight packs, DLLs, complete downloaded corpora, state snapshots and literature full text. Token IDs describe the small selected windows and do not grant rights to the source corpora. Source links and their original rights still apply. No DOI or arXiv ID has been assigned. These are release candidates until publication and license metadata are completed.

## Two-checkpoint complete-pack follow-up

The [matched-budget record guide](evidence/2026-11-24-matched-budget/README.md) gives the packer, protocol freeze, scoring, and isolated offline-analysis commands. The study's [two-file source overlay](evidence/2026-11-24-matched-budget/engine_source_overlay.zip) restores the exact engine bytes that differed locally from the pinned Git base. The independent `experiments/review_matched_budget.py` checker consumes the complete evidence directory without model assets. A separate [native format audit](evidence/2026-11-24-native-inventory/README.md) accounts for the descriptor bytes in each native FP16 planning file. Neither step is a new certification.

## Calibrated allocation and grammar task

The [separate study](evidence/2026-11-24-calibrated-allocation/README.md) freezes calibration snippets, eligibility, score, byte budget, the 256 BLiMP pair identities, and the native cross-checks before selection. Its saved-record analysis has separate native, task and probe phases. The [original execution recovery note](evidence/2026-11-24-matched-budget/RECOVERY.md) explains how incomplete 2.9B work resumed without changing the parent experiment.

## Offline reanalysis

For the calibrated comparison, the native, task, and probe summaries can be regenerated from the archived JSON without a model. `native_scorecard.py small` and `task_agreement_review.py small --probes` produce compact human-readable reviews, and accept `large` as well. `allocation_crossfit.py` recomputes the cross-file sensitivity diagnostic from recorded derivatives. The separate forward-only central-difference audit and public-packer replay require the identified checkpoint files and are documented in the calibrated evidence directory. After the complete manuscript build, `experiments/finalize_allocation_submission.py` builds the J.UCS copy, extracts its local review archive and runs its saved-record audit. See [article build details](jucs/README.md).

Use Python and NumPy. The recorded environment is Python 3.14.3 and PyTorch 2.13.0+cpu; PyTorch is unnecessary for this step. From the extracted artifact root:

```powershell
python analyze_evidence.py
```

This recomputes per-window means from 128 per-target rows, treatment deltas, paired 5,000-resample percentile intervals and family counts. It checks target position sequences, matching dataset/window IDs, stored token hashes, agreement with reported loss means/intervals and the recorded continuation exactness flags. It does not execute inference, rerun native measurements or prove the source measurements correct.

Run the reviewer-facing audit after the reanalysis:

```powershell
python audit_recorded_evidence.py
```

It writes `analysis/rigor_audit.json` with the estimand, window count,
relative effect sizes, exact two-sided sign sensitivity and continuation
counts. The sign values are descriptive sensitivity checks over the eight
selected windows; they are not population-level significance claims.

To regenerate the additional report figures from the repository root, run:

```powershell
python papers/build_paper_figures.py --evidence-root papers/research_2026/release/2026-10-22/research-artifact/recorded
```

This writes `research_2026/figures/precision_contrasts.pdf`,
`research_2026/figures/supporting_evidence.pdf` and
`research_2026/figures/precision_followup.pdf` alongside the historical
technical-note figures. It reads saved JSON evidence and the explicit scenario inputs
used by the historical model scripts; it does not run a native model. The
evidence-root argument is required when the private `_local_paper_studies`
directory is unavailable.

For the component, deployment, shared-session and corrected paired pilot
plots, run the following from the repository root with Matplotlib and NumPy:

```powershell
python papers/research_2026/build_manuscript_figures.py
```

This uses saved analysis JSON, including copies of the historical pilot
summaries under `evidence/2026-11-15-visuals/historical/`. It does not run
inference or bootstrap resampling. It records all plotted values, source
hashes and output hashes in `evidence/2026-11-15-visuals/figure_provenance.json`.
The endpoint group-refinement plot selects both candidate and reference;
the earlier plot had selected the candidate's all-U8 comparison by mistake.

The same command also writes the historical sensitivity figures. Paper 1's
analytical inputs can be printed independently with
`python papers/paper1_o1_streaming_foundation_model.py`.

Build the combined manuscript PDF from the repository root with
`powershell -NoProfile -ExecutionPolicy Bypass -File papers/research_2026/build.ps1`.
Compile the five connected notes separately with pdfLaTeX if those PDFs need
updating. The historical standalone `.tex` files are technical notes; the
combined manuscript is the primary account. Add `-IncludeWorkingNote` to
the build command only when the earlier precision note also needs rebuilding.

## 30 October consolidated-report follow-up

The main report's new validation study is separate from the 22 October release
artifact. It fixes its protocol before candidate scoring, downloads only the
three small public validation sources listed in `protocol.json`, and writes all
outputs below `papers/research_2026/evidence/2026-10-30/`:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/consolidation_study.py prepare
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/consolidation_study.py quality-small
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/consolidation_study.py quality-large
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/consolidation_study.py systems
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/consolidation_study.py summarize
```

The native runs require the local 0.1B and 2.9B checkpoint files and their
converted FP16 binaries under `test_model/`. `quality-small` uses 12 selected
windows and 256 targets per window. `quality-large` uses six selected windows
and 128 targets per window. The systems study uses unequal prompts, 16 output
tokens per session, five alternating trials and one loaded 0.1B engine. It
checks exact greedy text equality and records provider streamed bytes. The
provider bytes are logical engine counters under a warm page cache, not device
SSD traffic. `summary.json` is a derived report input; the per-target JSON
files are the source records.

## 12 November normalization-component study

The frozen runner is `experiments/normalization_study.py`. Its protocol and
selected token windows were saved before candidate scoring. Records are in
`evidence/2026-11-12/`. The study uses one 0.1B checkpoint, six disjoint new
windows, 256 context tokens and 512 scored targets per window. It tests nine
policies, including the native reference, all-control U8, four partial
normalization-preservation policies, full normalization preservation, and
FP16/BF16 rounding of normalization with other controls native.

This is a numerical intervention through dense native uploads. It does not
execute a packed normalization kernel or measure a deployed memory saving.
Policy byte counts include U8 codec headers and native bytes for preserved
targets. The floating-point rounding rows count hypothetical two-byte
normalization payloads without a container header. Their actual execution
still uses the same native allocations. The source normalization tensors are
BF16 and the native normalization allocations have four bytes per element;
the provenance record distinguishes these facts.

Run the identity-checked October evidence audit without checkpoints or a
native library, from the repository root. Python 3.11 or newer and NumPy are
required. Select a fresh output filename because existing reports are
preserved:

```powershell
python papers/research_2026/experiments/audit_followup.py --output tmp/followup_reanalysis.json
```

To reanalyze the November per-target records, use a fresh directory. This
copies only the protocol and complete numerical record, checks target/window
identities and byte totals, and writes an independent derived report:

```powershell
python papers/research_2026/experiments/reproduce_normalization.py analyze --output-dir tmp/normalization_reanalysis
```

For a native rerun, use the engine CPU environment with the same checkpoint,
converted FP16 binary, native backend and three local source text files used
by the October runner. The wrapper selects a new destination so the frozen
records cannot be overwritten. The protocol date remains the study's
12 November revision date; `invocation_*.json` records the actual UTC time of
each later invocation.

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/reproduce_normalization.py prepare --output-dir tmp/normalization_rerun
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/reproduce_normalization.py run --output-dir tmp/normalization_rerun
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/reproduce_normalization.py analyze --output-dir tmp/normalization_rerun_analysis --recorded-dir tmp/normalization_rerun
```

The analysis recomputes all window means from target records, checks token
hashes and sequences, pairs by source and window ID, checks the complete
treatment list and sums encoded bytes. It reports ordinary window resampling,
resampling within fixed source strata, leave-one-source-out means, and
128-target segments of the longer trajectory. These are descriptive checks
within the selected inputs. Only three source files and one checkpoint
contribute to the component study.

The native run records exact dense round-trip parity, source and binary
hashes, the dirty Git state, runner and module hashes, per-target losses and
per-control reconstruction errors. `normalization_provenance.json` adds a
post-start inspection of source dtypes, native allocation sizes and the
discovered native-library hash. It is labeled as an inspection, separate
from the runner's recorded pre-scoring environment. No clean-machine
reproduction or physical storage measurement was performed in this revision.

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

## 12 November practical deployment study

The deployment record is in `evidence/2026-11-12-practical/`. It evaluates an
executed 2.9B grouped-U8 g32 pack, native FP16 and native Q4_K on identical
fresh windows. The primary protocol is frozen before scoring. It binds every
engine Python source, native Python binding, DLL and model input to a hash.
Each configuration scores 384 targets. Nine fresh timing processes each
measure load, a first request and a repeated request of 16 generated tokens,
with Windows current/peak working set and 25-ms samples.

Use a new output directory for a native rerun:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py prepare --output-dir tmp/practical-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py run --output-dir tmp/practical-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_deployment.py analyze --output-dir tmp/practical-new
```

For evidence-only analysis, copy the saved protocol, windows, three complete
`quality_*.json` records and nine `timing_*.json` records into a new directory,
then run `analyze` there. It checks window and target identities and recomputes
the means and paired intervals. It loads NumPy, with no native inference.

The `2026-11-12-practical-pread/` extension changes only `io_backend` to
`pread`. The original quality protocol was stopped after one complete
64-target window because that window took 303.62 seconds versus 50.87 under
mmap. Its records and `deviation.json` preserve the actual scope. It is not a
completed 384-target pread evaluation.

A separate protocol, frozen after that stop and before any pread request
trial, measures three fresh timing processes in
`2026-11-12-practical-pread-timing/`. It uses the same artifact and request
workload, and keeps the single saved window as a numerical diagnostic:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py prepare --output-dir tmp/pread-timing-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py run --output-dir tmp/pread-timing-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/practical_pread_timing.py analyze --output-dir tmp/pread-timing-new
```

The wrapper reads the published parent and diagnostic records by default.
The original full extension runner remains available as `practical_io.py`.
Lower process working set may move file-page accounting into the system
cache; it does not demonstrate lower system-wide memory demand or a minimum
device RAM requirement. File reads warm the inputs before timing. No physical
device traffic or production request-arrival experiment is performed.

The separate shared-session check captures every session's logits and states
at the native batch boundary through the existing `generate_batch` API:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_session_parity.py prepare --output-dir tmp/shared-parity-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_session_parity.py run --output-dir tmp/shared-parity-new
```

It compares seven session trajectories at 112 predicted-token positions.
Instrumentation copies outputs without changing arithmetic. This is a
correctness diagnostic, separate from the October timing study.

The claim ledger derives precision-byte costs, loss-penalty removal, batch
rates and the read-interface tradeoff from those saved records:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/capture_practical_claims.py --output tmp/practical-claims-check.json
```

It binds its sources by SHA-256 and writes to a new path. The published
derived record is `evidence/2026-11-12-practical/practical_claims.json`.
For a combined saved-record audit, including fresh copies for both frozen
analyzers and an exact comparison of their numerical output, run:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/audit_practical_claims.py --output-dir tmp/practical-audit-new
```

The destination must not already exist. This command also checks frozen
source and native-library identities, every recorded evidence-manifest hash,
the shared-session summaries and the 30 continuation checks. It performs no
native inference.

## 24 November complete-pack normalization study

The paired complete-pack records are in
`evidence/2026-11-24-packed-norm/`. The frozen protocol binds both candidate
packs, the 2.9B checkpoint, native library, code and the same six windows as
the earlier deployment evaluation. The all-U8 pack is a diagnostic because it
fails the existing multi-step parity gate. Only the normalization-preserving
pack passed qualification and received a certificate; only that pack was
timed. The recorded certificate scope is three prompts with eight
reference-greedy steps each, not a general guarantee.

To reproduce the pack and evaluation on the recorded host, select fresh pack
and evidence directories, then run:

```powershell
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1g-2.9b-20260526-ctx8192.pth --output _local_paper_studies/2026-11-24-packed-norm-new/legacy --pack-codec scale_u8_grouped --scale-group-size 32 --trinity-quality-preset legacy --pack-layout layer_grouped
.venv-cpu/Scripts/python.exe -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1g-2.9b-20260526-ctx8192.pth --output _local_paper_studies/2026-11-24-packed-norm-new/preserve_norm --pack-codec scale_u8_grouped --scale-group-size 32 --trinity-quality-preset preserve_norm --pack-layout layer_grouped
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py prepare --packs _local_paper_studies/2026-11-24-packed-norm-new --out papers/research_2026/evidence/2026-11-24-packed-norm-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py run --packs _local_paper_studies/2026-11-24-packed-norm-new --out papers/research_2026/evidence/2026-11-24-packed-norm-new
```

Each completed run writes immutable records. For evidence-only reanalysis,
copy `protocol.json`, `gate_*.json`, `quality_*.json` and
`request_preserve_norm_*.json` to a fresh directory, then run:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/packed_norm.py analyze --out tmp/packed-norm-analysis
```

Analysis needs the historical saved windows and produces a new analysis and
hash file; it does not load checkpoints or execute inference.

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

# Supplemental LUT comparison, summarized in Appendix B
python native/experiments/paired_lut_quality.py

# Supplemental packed/reuse timing, Appendix B
python native/experiments/run_studies.py codecs
python native/round2/experiments/systems_research.py reuse

# Earlier shared-session study, summarized in Appendix B
python native/round2/experiments/systems_research.py batching

# Saved-state continuation, Appendix B; generate DAGs first
python native/experiments/run_studies.py states
python native/round2/experiments/systems_research.py continuation

# Supplemental retention replay, Appendix B
python native/experiments/run_studies.py promotion
python native/round2/experiments/systems_research.py promotion
```

The matrix-promotion follow-up reads the preceding reuse timings. The continuation follow-up selects the latest complete state-DAG run in `native/tmp/`. Neither requires original state snapshots. The native corpus script downloads only two small files if absent, with a 2 MB cap per file, and now requires their recorded hashes to match before evaluation.

| Dataset | URL | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| WikiText-2 preprocessed test | https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt | 1,256,449 | `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0` |
| Penn Treebank preprocessed test | https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt | 449,945 | `dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0` |

## 25 November comparison of HTTP serving policies

The [same-endpoint trace](evidence/2026-11-25-http-shared-trace-v2/README.md)
compares one and four workers with the opt-in shared-layer queue on Windows.
The measured source revision is available as a source overlay anchored to
the recorded checkout and submodule commits. Run the study commands on a
quiet host with the 0.1B BF16 pack in place. Verify the public checkpoint
hash and reconstructed `weights.bin` against the protocol; pack JSON can
contain the original checkpoint path, so keep a fresh protocol if that path
differs. The saved-data reviewer needs no model or Windows runtime:

```powershell
python papers/research_2026/experiments/review_http_shared_trace.py
```

## Reconstruct the 2.9B pack for the native studies

The [standalone runtime source snapshot](release/2026-11-25-engine-v5/runtime-source.zip)
contains the engine overlay, the exact native fork revision, and ggml. It
lets a reviewer build the native path without fetching the fork. Its
`START_HERE.md` describes the CPU build and its verifier checks the extracted
source bytes. The source snapshot enables native pack and plan replays.
For ChatRWKV serving studies or a different historical configuration, use
the source overlay and matching study record.

The [Fedora WSL2 replay](evidence/2026-11-25-native-plan-fedora-wsl-v2/README.md)
built the snapshot in a fresh Linux directory and repeated the smaller
0.1B plan comparison. Its model-free audit compares both Fedora arms
with the saved Windows records and checks the exact input hashes.

Use the [2.9B G1G checkpoint pinned to upstream revision
`71b1cb5`](https://huggingface.co/BlinkDL/rwkv7-g1/resolve/71b1cb540f25fc948691c52934a3775a3b3c3fcc/rwkv7-g1g-2.9b-20260526-ctx8192.pth).
The checkpoint is 5,896,273,469 bytes with SHA-256
`3d118ed77fe94e63e6fc0a6afd5a4fac49fe70da4e3d9d91b628951bb55dd798`.
Work in a fresh checkout with the corresponding engine source overlay.
The first command verifies the supplied metadata with no model files.
The packer writes to a fresh directory; the later audit checks both the
tensor entries and every payload byte. If an audit fails, keep the original
and rebuilt metadata in place for diagnosis.

```powershell
$ErrorActionPreference = 'Stop'
$py = '.venv-cpu/Scripts/python.exe'
$audit = 'papers/research_2026/experiments/audit_deployment_metadata.py'
$study = 'papers/research_2026/evidence/2026-11-25-native-plan'
$inputFile = 'test_model/rwkv7-g1g-2.9b-20260526-ctx8192.pth'
$newPack = 'tmp/native-plan-reproduction/pack'
& $py $audit
if ($LASTEXITCODE -ne 0) { throw 'Recorded metadata audit failed' }
if ((Get-Item $inputFile).Length -ne 5896273469 -or
    (Get-FileHash $inputFile -Algorithm SHA256).Hash -ne '3d118ed77fe94e63e6fc0a6afd5a4fac49fe70da4e3d9d91b628951bb55dd798') {
    throw 'Checkpoint identity differs'
}
if (Test-Path $newPack) { throw 'Choose a fresh pack directory' }
& $py -m rwkv_ssd.tools.pack_runtime --input $inputFile --output $newPack --model-family rwkv7 --pack-codec scale_u8_grouped --scale-group-size 32 --trinity-quality-preset native_safe --pack-layout layer_grouped
if ($LASTEXITCODE -ne 0) { throw 'Packer failed' }
& $py $audit --rebuilt-pack $newPack
if ($LASTEXITCODE -ne 0) { throw 'Rebuilt pack differs from the measured one' }
Copy-Item -LiteralPath "$study/pack_metadata/manifest.json","$study/pack_metadata/meta.json","$study/pack_metadata/quality_certificate.json" -Destination $newPack
& $py -m rwkv_ssd.runtime.native_plan verify --plan "$study/rwkv7-g1g-2.9b.plan" --pack $newPack
if ($LASTEXITCODE -ne 0) { throw 'Plan binding failed' }
```

The expected payload is 3,689,844,744 bytes with SHA-256
`f4a72cfbece241d252d263abc5cfdc32820cae51f625189725a9441e13f169f4`.
The plan uses the exact manifest bytes, so a regenerated manifest that
describes the same payload is insufficient by itself. The three JSON files
are supplied to recreate the measured binding after the payload check.
The supplied plan is sufficient for deployment once the pack matches;
the FP16 native file is still needed to repeat the full-file baseline or
to construct a new plan.

A [local reconstruction](evidence/2026-11-25-native-plan-pack-rebuild/README.md)
from the verified PyTorch checkpoint recreated the exact payload and
tensor entries. After installing the archived metadata, the plan replay
matched the four generated IDs, final logits and recurrent state bytes of
the original full-file run. These results verify the recipe on the study
host; they do not establish a cross-host build.

The included 0.1B plan is retained for auditing the smaller comparison. It
binds to that study's original manifest bytes. Generate a new plan against
your local BF16 manifest if its hash differs, even if its payload matches.

## 25 November native private commit study

The [baseline evidence](evidence/2026-11-25-native-commit-budget/README.md)
contains one fixed trace per cap and configuration, including all failures.
For saved-data analysis, Python alone is sufficient:

```powershell
python papers/research_2026/experiments/analyze_native_commit_budget.py --folder <fresh-directory-with-copied-baseline-records>
```

For a fresh native run, use 64-bit Windows, the named and hashed 2.9B pack
and resident artifacts, and the pack-bound plan in the [native-plan
study](evidence/2026-11-25-native-plan/README.md). Prepare the baseline DLL
at the runner's recorded path with the plan patch only. The measured build
used Ninja, Strawberry GCC 13.2.0, Release, `RWKV_NATIVE=ON`, and
`RWKV_LTO=OFF`. The baseline Python decoder predates the
[in-place cast patch](evidence/2026-11-25-native-commit-budget/grouped-u8-decode.patch);
reverse that isolated patch in the baseline checkout. Compare the inputs
to the historical protocol before freezing a new run. Fresh builds can
have different DLL hashes; report them rather than overwriting history.

```powershell
$budget = 'tmp/native-commit-independent/baseline'
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_commit_budget.py prepare --out $budget
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_commit_budget.py run --out $budget
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/analyze_native_commit_budget.py --folder $budget
```

Run one cohort at a time with no competing benchmarks. Distinguish `Job`
private commit from process working set and system RAM. Keep errors and
memory limit notifications for failed cells. The raw post-failure peak
counters can exceed the configured threshold and should not be taken as
bytes admitted by the cap.

The [candidate replay](evidence/2026-11-25-native-commit-replay/README.md)
uses the decoder patch and applies the separate allocation guard after the
native plan patch. Build the candidate in `tmp/native-commit-build`, retaining
the baseline DLL. With the archived baseline records in the runner's
default evidence directory, freeze and run a new candidate folder:

```powershell
$replay = 'tmp/native-commit-independent/replay'
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_commit_replay.py prepare --out $replay --library tmp/native-commit-build/bin/librwkv.dll
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_commit_replay.py run --out $replay
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/native_commit_replay.py summarize --out $replay
```

## Native embedding row lookup under a private commit cap

The matched follow-up needs the same 2.9B grouped-U8 pack and native plan.
Build the guarded DLL and put it at the path defined in
`experiments/native_row_embedding.py`; its measured hash is in that
study's protocol. Use the source overlay for this experiment's Python
sources. The runner toggles `RWKVCPP_NATIVE_ROW_EMBEDDING` for each cell
and verifies which path ran.

```powershell
$py = '.venv-cpu/Scripts/python.exe'
$exp = 'papers/research_2026/experiments'
$rowRun = 'tmp/native-row-reproduction'
& $py "$exp/native_row_embedding.py" prepare --out $rowRun
& $py "$exp/native_row_embedding.py" run --out $rowRun
python "$exp/review_native_row_embedding.py" --folder $rowRun
```

Omit `--folder` from the last command to audit the original raw records
without Windows or a model. A denied Job allocation can be accompanied by
an attempted peak above the cap; use successful measured peaks to compare
admitted runs. This is not a limit on installed RAM.

The [controlled context study](evidence/2026-11-25-native-embedding-context/README.md)
uses the same pack and library for 32 and 256 input tokens, plus two
generated tokens. Its saved-data auditor checks six raw log and JSON
pairs, row byte accounting, and exact embedding, logit and state digests.
Reproduce the original analysis with
`python papers/research_2026/experiments/review_native_embedding_context.py`.

## Controlled serving and storage replays

Audit the saved same-process HTTP results and the generation storage records
without any models or Windows APIs:

```powershell
python papers/research_2026/experiments/review_http_queue_control.py
python papers/research_2026/experiments/review_windows_generation_io.py
```

Native replay requires the corresponding engine source overlay, model files
and Windows environment. A new run must use a fresh evidence directory.
The frozen HTTP inputs are the same 0.1B checkpoint and BF16 pack as the
same-endpoint worker study. For storage use the 2.9B production grouped-U8
pack, native plan and guarded DLL identified by the generation protocol.
Use the Windows `PhysicalDisk` counter instance for the device holding
the pack. The measured instance was `0 C:`.

On a fresh checkout, place the [0.1B checkpoint](https://huggingface.co/BlinkDL/rwkv7-g1/resolve/main/rwkv7-g1d-0.1b-20260129-ctx8192.pth)
at `test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth`. Build the BF16
pack into the runner's expected directory only if that directory is absent:

```powershell
python -m rwkv_ssd.tools.pack_runtime --input test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth --output test_model/runtime_pack --model-family rwkv7 --pack-codec none --pack-layout default --scale-group-size 64
Get-FileHash test_model/runtime_pack/weights.bin -Algorithm SHA256
```

The measured payload SHA-256 is
`c1c6a395fd89c828782a325254c81b095635567a0299a4a93c887e260c81f603`.
Verify the checkpoint hash in the frozen protocol. Pack metadata can
contain a different input path or additional provenance fields in a fresh
build; freeze those identities again in the reproduction directory. In a
[local rebuild](evidence/2026-11-25-http-pack-rebuild/README.md) from an empty
output directory, both the payload hash and all per-tensor manifest entries
matched. The top-level metadata differed.

```powershell
$py = '.venv-cpu/Scripts/python.exe'
$exp = 'papers/research_2026/experiments'
$queueRun = 'tmp/queue-control-reproduction'
& $py "$exp/http_queue_control.py" prepare --out $queueRun
& $py "$exp/http_queue_control.py" run --out $queueRun
& $py "$exp/review_http_queue_control.py" --folder $queueRun

$ioRun = 'tmp/generation-io-reproduction'
& $py "$exp/check_windows_aligned_pack.py"
& $py "$exp/windows_generation_io_v2.py" prepare --out $ioRun --counter '0 C:'
& $py "$exp/windows_generation_io_v2.py" run --out $ioRun
& $py "$exp/review_windows_generation_io.py" --folder $ioRun
```

Check exact responses and byte accounting first. Report raw times and
device counter differences independently on another host; both depend on
the workload and platform. The unbuffered adapter is a measurement tool
used by the study runner. The engine's default store is unchanged.

## Windows and Fedora numerical portability

The [array replay](evidence/2026-11-25-native-portability-magnitude/README.md)
uses the prior v5 standalone source, the two original platform libraries and
the exact 0.1B pack and plan. The protocol freezes both reference studies.
The saved arrays reproduce those studies' final digests. Recompute their
numerical differences with NumPy as described in the study README. The
review package's model-free audit checks their raw bytes against the frozen
historical output signatures.

## Native system-prefix replay

The [two-candidate replay](evidence/2026-11-25-native-prefix-single-sweep/README.md)
uses the same 0.1B BF16 and 2.9B grouped-U8 packs and plan inputs for cache
disabled, cold and warm calls. To check its saved results without a model:

```powershell
$evidence = 'papers/research_2026/evidence'
python papers/research_2026/experiments/review_native_prefix_sweep.py --two-pass "$evidence/2026-11-25-native-prefix-cache-candidate" --one-sweep "$evidence/2026-11-25-native-prefix-single-sweep"
```

For a native replay, first match the pack, plan, tokenizer, vocabulary and
library inputs listed in the historical protocols. Use the runtime source
containing single-sweep capture. `native_prefix_replay.py prepare --stage`
takes the directory containing `rwkv_ssd`; pass its `--model` (`small` or
`large`) and a new `--out` directory. Then run `native_prefix_replay.py run`
with that output directory and audit it with `review_native_prefix_replay.py`.
The historical two-pass variant uses the first patch and the token helper,
anchored to its recorded source. The Windows paths in each fresh protocol
reflect the reproduction environment. The warm arm uses an explicitly
injected in-memory cache; this is not a persistent cache replay.

The separate [counterbalanced timing evidence](evidence/2026-11-25-native-prefix-timing/README.md)
uses `native_prefix_timing.py` with the same `prepare`, `run`, `--stage`,
`--model` and `--out` interface. It includes six small and three large rounds.
Recompute the saved timings with `review_native_prefix_timing.py --folder`
for each model. On a new host, report fresh results alongside the archived
figures and keep startup and priming costs separate.

## Source map

Pack definitions and codecs: `rwkv_ssd/runtime/manifest.py`, `pack_codec.py`, `trinity_codec.py`, `trinity_codebook.py`, `pack_overlay.py`.

Execution and memory: `weight_provider.py`, `lut_gemm_fused.py`, `rwkv7_linear.py`, `ggml_weight_bridge.py`, `scheduler.py`, `prefetch.py`, `promotion_planner.py` in the same runtime directory. Backend integration is in `rwkv_ssd/backends/rwkvcpp.py` and `rwkv7_forward.py`.

State: `rwkv_ssd/runtime/state_delta_dag.py`, `state_parking.py`, `state_cache.py`.

Design/status: `ENGINE.md`, `docs/V1_STREAMING.md`, `docs/SSD_STREAMING_FRONTIER.md`, `docs/PROJECT_STATUS.md`, `docs/OPPORTUNITY_ATLAS.md`, `docs/REPOSITORY_AUDIT.md`. Current source status may differ from the measured revision; use that revision for native reproduction.

## What this revision actually ran

The 30 October follow-up ran on the existing local native engine and
checkpoints. Its source hashes, selected windows, per-target losses, logical
provider byte counters and paired intervals are recorded under
`papers/research_2026/evidence/2026-10-30/`. In `summary.json`, `environment`
records the protocol/run environment; `analysis_environment` records the
later summary invocation. The per-run JSON files retain the exact script hash
associated with each native run. The follow-up extends the
selected-window numerical result and warm-cache batch timing; it is not a
clean-machine reproduction or physical-SSD measurement. The original
22 October submission bundles were not refreshed and remain an earlier
snapshot. Exact analysis of the older saved-evidence records still reproduces
their reported means and intervals.

## Rights for the manuscripts

The two current manuscripts, their editable source, and author-created figures are licensed under CC BY 4.0. See `LICENSE-manuscripts.txt` in the manuscript package. Author-created evidence records and derived analysis outputs use `LICENSE-evidence.txt`. The current engine and research scripts use the separate software license in the repository root LICENSE and NOTICE. Older prepared archives retain the terms included with those snapshots. Third-party inputs are not silently covered by either statement.

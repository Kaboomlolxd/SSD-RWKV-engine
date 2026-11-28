# Repository hygiene

The repository root contains source code, documentation and a few research
artifacts. Generated files should stay out of the source tree whenever the
tool allows it.

## Keep these areas separate

- `rwkv_ssd/`, `app/`, `backends/`: engine and serving code.
- `tests/`: automated tests and test helpers.
- `bench/`: active benchmark programs and reviewable result metadata.
- `docs/`, `ENGINE.md`, `README.md`: current user and developer guidance.
- `papers/`: archived manuscript sources, technical notes and small result files.
- `archive/`: superseded plans, experiments and historical documents.
- `test_model/`: local checkpoint inputs and the ChatRWKV submodule. The
  development workspace keeps one `.pth` each for 0.01B, 0.1B, and 2.9B.
- `simulations/`, `research/`, `storage_bench/`: research code, separate from
  production inference code.
- `backends/albatross_ref/`: ignored external checkout for the
  [Albatross CUDA adapter](BACKENDS.md#nvidia-albatross). The engine bridge and
  revision-pinned Colab notebook are tracked in the main repository.

## Generated directories

The following are local outputs and can be deleted when they are not in use:

- `.pytest-*`, `audit-pytest-tmp*`, `.ruff_cache`
- `build/`, `dist/`, `bin/`, `*.egg-info/`
- `graphify-out/`
- root-level demo or generated pack directories such as `demo_pack/` and
  `rwkv7-0.01b.pack/`
- `.decode_cache/` inside a generated pack
- `papers/research_2026/release/` and `papers/research_2026/review/`
- `tmp/` for local scratch work and generated diagnostics

The large payloads under `_local_paper_studies/` were removed on 26 November
2026. If you rerun a study, treat newly generated packs, reference arrays and
snapshots as local outputs. Keep the small result files or scripts you still
need. For routine development, see
[how to prepare one pack and disable the disk cache](MODEL_IMPORT.md#local-development-with-one-pack).

The root `.gitignore` covers these paths. If a Windows process has a test
directory open, close that process before deleting the directory. A locked
`.pytest-tmp/` directory is safe to leave in place; it is ignored and will be
reused or removed by the test tooling later.

## Where new work goes

Put a new engine feature in the relevant package under `rwkv_ssd/` and add a
focused test under `tests/`. Put a benchmark in `bench/`, with its result in
`bench/results/` only when the result has enough metadata to reproduce it.
Put a paper experiment in its paper or artifact workspace, not beside the
engine package. Move superseded documents to `archive/` rather than creating a
second current status document.

## Quick inventory

```powershell
git status --short
git ls-files | Sort-Object
```

Do not add virtual environments, model weights, native binaries, generated
packs, test sandboxes or LaTeX build products to Git.

# SSD-RWKV research manuscripts

The current manuscript revision has one cumulative report and one focused companion by **Jincheng Shen**, with no institutional affiliation:

1. **Main technical report.** [PDF](main_technical_report.pdf), [editable Markdown](sources/main_technical_report.md), [LaTeX](main_technical_report.tex). Architecture, measured scope and five supporting technical evaluations as Appendices A-E.
2. **Focused precision paper.** [PDF](01_recurrent_control_precision.pdf), [editable Markdown](sources/01_recurrent_control_precision.md), [LaTeX](01_recurrent_control_precision.tex). The strongest matched result, preserving normalization precision in one RWKV-7 checkpoint.

Papers 1 through 4 and BlockPack are now connected technical notes under `../`. They are not independent validated papers. The report incorporates their useful design questions in Appendix F and states why their scenario inputs, unresolved mechanisms or invalid replication do not support standalone performance claims. The report and focused precision paper share the same precision evidence.

The release now includes an evidence ledger, window-level paired effects,
explicit weighting and multiplicity language, and a portable recorded-evidence
audit. These additions improve auditability; they do not expand the underlying
single-checkpoint study into a population-level validation.

The 30 October follow-up adds selected validation windows for 0.1B and 2.9B checkpoints and an unequal-prompt batching study. The 2.9B result is a short scale check; the batching counters are logical provider bytes under a warm page cache. Neither establishes physical-SSD traffic, downstream quality equivalence or an integrated compact-runtime advantage.

## Release status

The submission bundles under `release/2026-10-22/` are an earlier snapshot and do not include the 30 October follow-up or current manuscript edits. No current submission bundle has been prepared, uploaded or pushed. There is no DOI, arXiv identifier or acceptance claim. Author name and lack of affiliation are confirmed. ORCID and public contact details are omitted because none was supplied.

Both current manuscripts, their editable manuscript sources and author-created figures are licensed under **CC BY 4.0**, selected by the author on 22 October 2026. See [the manuscript license notice](LICENSE-manuscripts.txt) for scope. Author-created evidence records and derived analysis outputs use the scoped statement in [LICENSE-evidence.txt](LICENSE-evidence.txt). The current engine, research scripts and build tools use the [SSD-RWKV Engine License 1.0](../../LICENSE), with [NOTICE](../../NOTICE) and network attribution obligations. No MIT grant has been made. Third-party inputs retain their original rights. [Licensing options](LICENSING_OPTIONS.md) explains the distinction between manuscript reuse, code permissions and patents.

[Submission guide](SUBMISSION_GUIDE.md) gives record fields, separate source bundles, overlap notes and the remaining publication steps. [Reproduction guide](REPRODUCE.md) gives input hashes, source access, commands and claim boundaries. The separate evidence ZIP is prepared under the ignored `release/` directory. It contains research scripts and about 10.5 MB of recorded text/JSON before ZIP compression. It contains no model weights or full corpora.

## Build and prepare

The PDFs use standard LaTeX fonts and pdfLaTeX. They do not require Georgia, Arial, XeLaTeX, shell escape or a local bibliography program.

```powershell
./build.ps1
```

The build generates only the two current TeX files from `sources/` and compiles each twice. An existing Python and a TeX distribution with the standard packages in the preamble are needed.

`prepare_release.py` is pinned to `release/2026-10-22/`. Do not run it to
refresh this revision because it targets the historical snapshot. A future
release needs a new dated destination and a fresh package, hash, compilation
and rendering audit. The preparation script also needs the local ignored
`artifact_tools/` scripts, NumPy and ReportLab for offline reanalysis and the
vector figure. Downloaded evidence-ZIP users can run the contained analysis
without the original local archive. They need only NumPy. Native model reruns
have additional dependencies explained in REPRODUCE.md.

## Evidence checked in this revision

- Ran the frozen 30 October follow-up for selected-window precision on the 0.1B and 2.9B checkpoints and unequal-prompt shared-session timing on the local CPU engine.
- Recorded per-target losses, source and script hashes, provider byte counters and paired intervals under `evidence/2026-10-30/`.
- Recomputed text means and intervals from per-target recorded measurements, with explicit window pairing and token hashes.
- Recomputed the paired precision contrasts and reproduced the recorded continuation-check counts.
- Audited the estimand, equal-window weighting, relative effect sizes and exact sign sensitivity from the released evidence.
- Generated the figure from the recomputed JSON rather than hand-entered values.
- Compiled the two current manuscripts and five connected technical notes with pdfLaTeX.
- Rendered and reviewed every page of the seven current PDFs.

The follow-up used the existing local engine, checkpoints and dataset files. It is not a clean-machine reproduction, a full-corpus evaluation, a downstream task study or a run against physical SSD counters. The earlier 22 October release bundles remain unchanged and should not be submitted as the current revision. Unrelated working-tree changes were preserved.

# SSD-RWKV research manuscripts

The current release has two manuscripts by **Jincheng Shen**, with no institutional affiliation:

1. **Main technical report.** [PDF](main_technical_report.pdf), [editable Markdown](sources/main_technical_report.md), [LaTeX](main_technical_report.tex). Architecture, measured scope and five supporting technical evaluations as Appendices A-E.
2. **Focused precision paper.** [PDF](01_recurrent_control_precision.pdf), [editable Markdown](sources/01_recurrent_control_precision.md), [LaTeX](01_recurrent_control_precision.tex). The strongest matched result, preserving normalization precision in one RWKV-7 checkpoint.

The five earlier standalone manuscripts are retained under `superseded/2026-10-21/` for history. They are excluded from the current submission packages. The report and focused paper share the precision evidence and disclose this overlap.

## Release status

Prepared for Zenodo and arXiv as local release candidates. Nothing in this revision has been uploaded or pushed. There is no DOI, arXiv identifier or acceptance claim. Author name and lack of affiliation are confirmed. ORCID and public contact details are omitted because none was supplied.

Both current manuscripts, their editable manuscript sources and author-created figures are licensed under **CC BY 4.0**, selected by the author on 22 October 2026. See [the manuscript license notice](LICENSE-manuscripts.txt) for scope. The engine, research scripts and build tools retain their existing PolyForm Noncommercial license. No MIT grant has been made. The separate raw-evidence artifact still needs its own data rights statement before public deposit. [Licensing options](LICENSING_OPTIONS.md) explains the distinction between manuscript reuse, code permissions and patents.

[Submission guide](SUBMISSION_GUIDE.md) gives record fields, separate source bundles, overlap notes and the remaining publication steps. [Reproduction guide](REPRODUCE.md) gives input hashes, source access, commands and claim boundaries. The separate evidence ZIP is prepared under the ignored `release/` directory. It contains research scripts and about 10.5 MB of recorded text/JSON before ZIP compression. It contains no model weights or full corpora.

## Build and prepare

The PDFs use standard LaTeX fonts and pdfLaTeX. They do not require Georgia, Arial, XeLaTeX, shell escape or a local bibliography program.

```powershell
./build.ps1
```

The build generates only the two current TeX files from `sources/` and compiles each twice. An existing Python and a TeX distribution with the standard packages in the preamble are needed.

Maintainers who have the ignored original study archive can regenerate the separate evidence candidate and vector figure:

```powershell
python prepare_release.py --stage
./build.ps1
python prepare_release.py --package
```

The preparation script needs the local ignored `artifact_tools/` scripts, NumPy and ReportLab for offline reanalysis and the vector figure. Experiment and analysis scripts stay in the separate local artifact rather than the GitHub manuscript tree. Downloaded evidence-ZIP users can run the contained analysis without the original local archive. They need only NumPy. Native model reruns have additional dependencies explained in REPRODUCE.md.

## Evidence checked in this revision

- Recomputed text means and intervals from per-target recorded measurements, with explicit window pairing and token hashes.
- Recomputed the paired precision contrasts and reproduced the recorded continuation-check counts.
- Generated the figure from the recomputed JSON rather than hand-entered values.
- Compiled both manuscripts and the extracted arXiv source bundles with pdfLaTeX.
- Rendered and reviewed every page of the two manuscript PDFs.

No new native inference experiment, clean-machine model reproduction or engine test suite was run in this revision. The engine source and the user's unrelated working-tree changes were preserved. The local ZIP files remain excluded from Git; the manuscript sources, PDFs, guides and small preparation tools are the reviewable repository changes.

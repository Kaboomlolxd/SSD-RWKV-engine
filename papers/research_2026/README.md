# Research manuscripts

This folder contains a six-paper set and one integrating technical report about the RWKV SSD inference project. The PDFs are set as conventional, single-column research manuscripts. Markdown and LaTeX sources are included for editing.

## Read first

- [Main technical report, PDF](main_technical_report.pdf) · [Markdown](sources/main_technical_report.md) · [LaTeX](main_technical_report.tex)
- [Recurrent-control precision, PDF](01_recurrent_control_precision.pdf) · [Markdown](sources/01_recurrent_control_precision.md) · [LaTeX](01_recurrent_control_precision.tex)
- [Fixed-budget LUT metadata, PDF](02_fixed_budget_lut_metadata.pdf) · [Markdown](sources/02_fixed_budget_lut_metadata.md) · [LaTeX](02_fixed_budget_lut_metadata.tex)
- [Packed execution and reuse, PDF](03_packed_execution_reuse.pdf) · [Markdown](sources/03_packed_execution_reuse.md) · [LaTeX](03_packed_execution_reuse.tex)
- [Shared-layer sessions, PDF](04_shared_layer_sessions.pdf) · [Markdown](sources/04_shared_layer_sessions.md) · [LaTeX](04_shared_layer_sessions.tex)
- [Exact state continuation, PDF](05_exact_state_continuation.pdf) · [Markdown](sources/05_exact_state_continuation.md) · [LaTeX](05_exact_state_continuation.tex)
- [Lifetime-aware promotion, PDF](06_lifetime_aware_promotion.pdf) · [Markdown](sources/06_lifetime_aware_promotion.md) · [LaTeX](06_lifetime_aware_promotion.tex)
- [Reproduction notes](REPRODUCE.md)

The main report maps the project mechanisms to the evidence and open questions. The recurrent-control study has the clearest empirical story. The LUT repair study reports a sizable improvement over its uncorrected same-budget baseline, but the resulting model still has a large loss penalty. The other four studies describe measured systems tradeoffs, not broad performance claims.

## Evidence and release status

All six studies refer to engine commit `8ded4aa7f491843831dd750d1592cdcb5859aa38`. The scripts, raw measurements, text inputs, and checkpoint files remain in the author's separate local archive. The individual manuscripts include the commands that were used and identify this limitation. These files are not yet an artifact-complete reproduction release. Before peer review or an archive deposit, the experiment source and raw evidence need to be reviewed for licenses and sensitive data, then deposited with model access, input hashes, and a clean reproduction guide.

The author line uses the repository's configured Git author, Jincheng Shen. No institutional affiliation, email, ORCID, or coauthor list was supplied. Confirm authorship, acknowledgments, and affiliation before external distribution. The literature review was targeted rather than systematic. No paper claims that a broad mechanism was invented here.

## Build the PDFs

Install a TeX distribution that provides `xelatex`, Georgia, and Arial. From this directory in PowerShell, run:

```powershell
./build.ps1
```

The build converts the editable Markdown sources and compiles each PDF. It writes intermediate files beside the LaTeX sources; `.gitignore` excludes them.

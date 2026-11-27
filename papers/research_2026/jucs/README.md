# J.UCS reading copies

These are archived reading copies. Journal submission is no longer planned.
Saved evidence is available, but [live reruns require rebuilt inputs](../REPRODUCE.md#after-the-local-storage-cleanup).

[Engine article PDF](engine_systems.pdf) · [Engine LaTeX](engine_systems.tex) · [Editable engine framing](engine_article.md) · [Full technical report](../main_technical_report.pdf)

The engine article presents one systems study organized around layer reuse, independent workers, pack deployment and an enforced memory budget. The extended report retains the full precision evaluation, earlier experiments and supplementary plots. The [allocation-focused PDF](precision_allocation.pdf) and [its editable source](article.md) are earlier alternatives using overlapping evidence.

The current local review package contains the [article and evidence archive](../release/2026-11-25-engine-v12/engine-review.zip), the [source overlay](../release/2026-11-25-engine-v12/engine-source-overlay.zip), and a [standalone native runtime source archive](../release/2026-11-25-engine-v12/runtime-source.zip). The article now includes the controlled repeated-instruction result. The standalone source includes the matching ggml revision and the tested native prefix change. Start with the [short reviewer recipe](REVIEWER_START.md) to audit saved evidence or reproduce 0.1B plan parity. Use the [historical v5 runtime source](../release/2026-11-25-engine-v5/runtime-source.zip) for the exact Fedora replay and Windows–Fedora array study; that snapshot predates the prefix change. Neither source archive includes model weights. Use the [draft cover letter](engine_cover_letter.md) after filling in the persistent artifact URL and author details.

## Build

From the repository root, run `python papers/research_2026/jucs/build_article.py --article engine`. Use `--article precision` for the allocation variant. The script uses LuaLaTeX, Times New Roman and the publisher's [official V5 archive](https://lib.jucs.org/files_upload/109/J.UCSLaTeXTemplateV5.zip). It verifies the archive and style SHA-256 and caches the build assets under `_local_paper_studies/jucs-build/`. For an offline build, use `--kit PATH` to supply the unchanged archive. The style file is not relicensed with the paper. The generated TeX is usable separately with that style in the same directory and any cited figures under `figures/`.

## Historical editorial checklist

J.UCS [accepts original computer-science research and charges no author publication fee](https://lib.jucs.org/about). The draft does not contain sample publication dates, issue numbers, a fictional DOI, an invented affiliation, ORCID or email address. The author should add their preferred corresponding contact and check the draft disclosure of Codex (GPT-6), including whether any other AI tools or versions contributed in earlier work. The journal asks for specifics on AI use in writing, programming or data analysis and assigns responsibility to the human author. Supply a persistent link to the exact reviewed artifact and reconcile any overlap with public technical reports in the cover note. The historical October archives do not contain this revision.

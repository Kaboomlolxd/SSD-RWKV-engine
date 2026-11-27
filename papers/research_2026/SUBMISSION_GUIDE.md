# Zenodo and arXiv submission guide

> Archived plan from November 2026. Journal submission is no longer planned.
> See the [research archive](../README.md) for current context.

## Current manuscript plan, 25 November 2026

For J.UCS, start with the [engine systems reading copy](jucs/README.md). The extended technical report contains the full evaluation and supplements. The builder uses the official V5 journal style and leaves publication identifiers unset. The author must verify the AI disclosure and contact details and choose a stable public artifact before submission. The source and data licenses remain separate; the journal research article does not depend on changing the engine license.

Use the [draft cover letter](jucs/engine_cover_letter.md) with the reviewed
artifact URL. Before creating a public record, review the archive's
diagnostic paths and metadata. Deposit the source and evidence without
model files. Refer to the same version from the preprint, extended report
and GitHub README. A separate clean-host replication is the most useful
additional validation for this systems paper.

Use the [current review archive and source overlay](jucs/README.md) to
rehearse that handoff. A reviewer can start with the offline audit, then
recreate the 0.1B BF16 payload for a native trial. The 2.9B deployment
materials include the measured manifest, certificate and plan, plus a
[pinned checkpoint and reconstruction recipe](REPRODUCE.md#reconstruct-the-29b-pack-for-the-native-studies).
Include the standalone runtime source snapshot in the deposit: the main
repository is public, but anonymous GitHub access did not resolve its
pinned native fork during the review audit.
For an independent timing check, record both arms of the same experiment
on the new machine, with its hardware and thread settings.

Prepare one combined research manuscript and its supporting artifact. The
precision results now form part of `main_technical_report.pdf`; the earlier
focused draft is a working note. The default build produces the combined
paper. The two-manuscript records and overlap wording below describe the
historical 22 October packages, not the current submission plan.

For journal positioning, see [JOURNAL_PLAN.md](JOURNAL_PLAN.md). The named
preprints in this directory are not anonymous TMLR submissions. A separate
copy must follow TMLR's current format and anonymity requirements, including
supplementary artifacts. JOSS and JMLR MLOSS require an OSI-approved engine
license; the custom SSD-RWKV Engine License 1.0 does not qualify. JOSS also
requires adequate public development history, research-impact evidence, an
AI-usage disclosure and a software-focused article. Manuscript CC BY 4.0
does not relicense the software. The 12 November experiments and later
editorial revisions are absent from the historical packages described
below. See [the venue review](REVIEW_AND_BRAINSTORM.md).

## Prepared records

The packages listed below were prepared on 22 October 2026. They predate the
30 October follow-up and the current manuscript revision, so they are historical
release candidates and must not be submitted as the current versions. A new
package needs updated sources, PDFs, evidence, hashes and an independent audit.

Use three related Zenodo records if separate citations are useful:

1. The main technical report, resource type **Publication / Report**.
2. The focused precision manuscript, resource type **Publication / Preprint**.
3. The supporting research artifact, resource type **Dataset**, with its code license described separately.

Two manuscript records plus one artifact record avoid calling the five appendices independent papers. The artifact is shared by both manuscripts. Use related-identifier fields after actual DOIs exist. Do not reuse a manuscript DOI for the artifact. A single collection can group the records later.

Creator for each is **Shen, Jincheng**, person, given name Jincheng, family name Shen. Leave affiliation and ORCID empty. Do not infer a public email from Git configuration.

## Local files

`release/2026-10-22/` contains:

- `zenodo-main-report/` and `zenodo-precision-paper/`: PDF, minimal source archive, draft citation metadata, description and field sheet.
- `zenodo-artifact/`: evidence ZIP and record field sheet.
- `arxiv-main-report.zip` and `arxiv-precision-paper.zip`: single-root `main.tex` plus the referenced vector PDF. Each source bundle compiles independently.
- `research-evidence.zip`: recorded measurements, portable research scripts, offline analysis and guide.
- `SHA256SUMS.txt`: hashes of prepared submission files.

The field sheets are human review aids, not authenticated Zenodo API payloads. Manuscript rights are set to `cc-by-4.0`; the evidence artifact uses the scoped rights statement in `LICENSE-evidence.txt`. Publication-date and identifier fields remain pending. Do not feed them blindly to an API. The preparation date is 22 October 2026; it is not an assertion that publication occurred on that date.

## Finalize rights and public identifiers

Use CC BY 4.0 for both manuscript records and copy the scope from `LICENSE-manuscripts.txt`. Use the scoped custom rights text from `LICENSE-evidence.txt` for the evidence artifact. The current engine and research scripts use the root SSD-RWKV Engine License 1.0 and NOTICE. Older prepared archives retain their included software terms; rebuild packages before using current license metadata. Zenodo's public metadata terms and the deposited files' licenses are separate.

In a Zenodo draft, reserve a real DOI if you want it in the paper before publication. Add only that actual DOI to the manuscript availability section, rebuild, inspect the final PDF and replace the draft file. Set the publication date to the correct first-public date. Once actual records exist, link the artifact and the two manuscripts through related identifiers. The packages currently contain no invented DOI, publisher, venue, acceptance date or arXiv ID.

Check author, rights and record files in the draft, then publish when ready. The manuscript and evidence rights statements are selected; publication itself and DOI reservation remain separate steps.

## arXiv source submission

Submit each source ZIP separately, with pdfLaTeX and `main.tex` as the root. The bibliography is embedded, so no BibTeX/Biber step is needed. There are no font files, native model inputs, shell-escape commands, hidden folders or auxiliary build files in the bundles. The local extracted-bundle compile checks source completeness; arXiv's TeX environment and moderation remain authoritative.

The focused paper fits a machine-learning submission for consideration; **cs.LG** is a reasonable proposed primary category. The systems report may fit **cs.PF** or **cs.DC** depending on the category scope and moderation. These are suggestions, not promises of classification or acceptance. Independent authors can submit, but account endorsement can be required.

Select **CC BY 4.0** in arXiv's manuscript-license field. The engine software license is separate from the manuscript-license selection. The CC BY grant covers the manuscript and author-created figures identified in `LICENSE-manuscripts.txt`, not the separately licensed engine or third-party inputs. Check future journal/funder policies if relevant. arXiv's license choice for a submitted version cannot be revoked.

Suggested overlap note for submission comments or cover notes:

> The companion SSD-RWKV technical report summarizes the same recurrent-control precision experiment. This focused manuscript provides its detailed methods and results. The technical report also includes five supporting systems evaluations. The overlapping precision data are not independent replication evidence.

If both are submitted, identify the actual companion ID after assignment. Avoid describing either as peer reviewed unless it later becomes so.

## Reproducibility statement

The offline reanalysis was performed and agrees with the recorded text-loss means and conditional intervals. Native rerun scripts and documented model access are included. We did not perform a fresh native rerun in a clean checkout, recreate the runtime packs or redistribute weights. The manuscripts state those limits. Timing claims remain restricted to the measured CPU host, warm payloads and declared workload.

## Official guidance consulted

- arXiv TeX submission: https://info.arxiv.org/help/submit_tex.html
- arXiv licenses: https://info.arxiv.org/help/license/index.html
- arXiv endorsement: https://info.arxiv.org/help/endorsement.html
- Zenodo create upload: https://help.zenodo.org/docs/deposit/create-new-upload/
- Zenodo fields and rights: https://help.zenodo.org/docs/deposit/describe-records/

# Choosing a license for the next engine release

Decision note, 24 November 2026. The current grant is the [SSD-RWKV Engine License 1.0](../LICENSE). This note does not change it.

| What should a downstream operator have to do? | Best fit among the two options |
| --- | --- |
| Provide corresponding source when distributing covered binaries, with ordinary copyright and license notices. Running a modified server without conveying a copy is not, by itself, a source-distribution trigger. | Standard **GPLv3**. |
| Also offer corresponding source to remote users interacting with a modified covered program that supports network interaction. They need not publish unrelated infrastructure or the service's entire stack merely because it calls an API; the scope of the covered combined work matters. | Standard **AGPLv3**, especially if hosted modifications are the author's main concern. |
| Display the author's specific project credit in every service's documentation, including an unmodified hosted service. | The existing custom Section 10 addresses that goal. Neither stock license is an exact replacement. Do not append the old clause wholesale and call the result standard GPL/AGPL. |

Both stock licenses permit commercial use and charging for service. Neither requires payment to the author. The distinction is source access, not whether a company may sell the software. If the aim is **only** adoption and venue eligibility, standard Apache-2.0 is also OSI approved and has fewer obligations for downstream integrators. Choose the long-term terms you want for the engine; the systems research paper itself does not require choosing one of these licenses.

## Would the switch qualify the software for a journal?

It satisfies **one** condition. [JOSS submission guidance](https://joss.readthedocs.io/en/latest/submitting.html) requires an OSI-approved license, a research use case and substantial work, at least six months of public development and evidence such as releases and issue/PR activity. Independent users and a citable release would help make the case. JOSS also requires an AI-use disclosure covering the actual development history. [MLOSS instructions](https://www.jmlr.org/mloss/mloss-info.html) call for a recognised open-source license and evidence in the cover letter of an active user community. A numerical study from the engine's author is evidence of a research use case; it is not evidence of independent uptake.

## What can change

- First-party copyright holders (or an authorized rights holder) can license their contributions under new terms for a new release. Check co-authors, assignments, employer rights, imported/ported files and earlier inbound terms. In this checkout, the top-level Git history at `1d5f64a` lists two email identities for one displayed author; Git metadata alone does not establish ownership.
- `backends/rwkvcpp_ref` and `test_model/ChatRWKV` are submodules. The checked-out rwkv.cpp and ggml license files contain MIT grants. Preserve their notices, verify licenses for all shipped components, and document which modifications are first-party. Do not replace upstream submodule licenses. Do not assume model weights, corpora, manuscripts or evidence become copyleft. Existing CC BY and third-party grants stay distinct.
- Prior copies keep the permissions already granted to their recipients under their accompanying licenses. Use a new version and dated changelog rather than silently replacing the license in historical release bundles.

## Release checklist after the author decides

1. Choose an exact identifier, e.g. `AGPL-3.0-only` or `GPL-3.0-only`; choose `-or-later` only if recipients should be allowed to adopt later versions.
2. Replace the root license with the unmodified official text. Put the copyright and selected grant in first-party notices, retain applicable attribution, and remove the old mandatory hosted-credit language from current-version instructions.
3. Update `pyproject.toml`, root README, `NOTICE`, `docs/LICENSING.md`, release manifests, software-paper eligibility text and packaging metadata together. Check the source archive and built distribution for the corresponding license and notices.
4. Document how recipients obtain the exact corresponding source. For an AGPL-covered modified network deployment, expose a prominent, working source offer to its remote users. Tag the release and archive the source; a website credit alone does not meet this obligation.

Primary sources: [GPLv3 §§0, 5–6](https://www.gnu.org/licenses/gpl-3.0.html), [AGPLv3 §13](https://www.gnu.org/licenses/agpl-3.0.html#section13), [OSI: GPLv3](https://opensource.org/license/gpl-3-0), [OSI: AGPLv3](https://opensource.org/license/agpl-v3). Official license and venue texts checked on 24 November 2026.


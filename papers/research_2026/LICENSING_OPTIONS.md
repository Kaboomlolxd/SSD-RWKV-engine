# Publication and software licensing choices

> Historical decision guide dated 22 October 2026. On 15 November 2026,
> the author changed the current first-party software to the
> [SSD-RWKV Engine License 1.0](../../LICENSE), derived from Apache 2.0
> with network attribution obligations and an accompanying
> [NOTICE](../../NOTICE). Commercial use is now allowed under those
> conditions. Statements below about retaining PolyForm describe the
> earlier decision. See the [current licensing summary](../../docs/LICENSING.md).

Prepared for Jincheng Shen, 22 October 2026. This is a decision guide, not a new license grant or a legal opinion about an individual dispute. The engine's existing PolyForm Noncommercial 1.0.0 license remains in force. The author selected CC BY 4.0 for the two current manuscripts on 22 October 2026. MIT has not been applied to the new scripts.

## The distinction that matters

Copyright protects original expression, such as source code, manuscript text and figures. It generally does not protect the underlying algorithm, method or engineering idea. A copyright license sets conditions for acts requiring permission under that copyright. A patent, if granted and valid, can exclude activities within its claims even when another person independently develops an implementation. The rights are different in scope; PolyForm is not an inexpensive, weaker patent.

A paper can establish a dated public disclosure and make authorship/priority easier to document. A DOI is an identifier for a deposited work, not a patent, a legal ruling on ownership or an exclusive right to an idea. Academic norms also call for citation when building on another person's published work, which is distinct from whether copyright requires a license for an independently written implementation.

## What PolyForm actually does

PolyForm Noncommercial is drafted for software. It permits copying, changes and distribution for permitted purposes, with license/notice obligations. Noncommercial purposes are allowed. It expressly permits personal research and experimentation without an anticipated commercial application. It also expressly permits use by educational institutions and public research organizations regardless of the source of funding or obligations resulting from funding.

That makes ordinary university use more accommodating than the word "noncommercial" alone might suggest. It does not authorize a separate company's commercial product deployment merely because that company describes its activity as research. University spinouts and company partners need to examine who is using the software and for what purpose. The exact boundary in a dispute depends on facts and law.

The license's "Patent License" section grants a license to relevant patent claims the licensor can license. It does not create a patent, establish novelty, give ownership of all implementations or guarantee that a court will enforce every desired restriction. The existing text is available in the repository's root LICENSE.

Commercial users who need the actual implementation can ask the copyright owner for separate paid terms. That is a possible dual-licensing business. It requires sufficient rights in the relevant code, including contributions and dependencies. A buyer is not automatically obliged to pay because it read the paper or independently implemented the idea.

## Why using PolyForm on the paper is awkward

PolyForm speaks in terms of software and has software-specific copyright/patent provisions. Applying it to prose would create interpretation work without securing exclusive rights to the method. arXiv's standard manuscript-license menu does not include PolyForm. One can explain separate software terms in a paper while choosing an accepted manuscript license for arXiv.

The academic cost is mostly friction. Readers, librarians, publishers and repositories understand Creative Commons manuscript licenses. A software license on a paper makes permissions for translations, figures and republication less clear. Noncommercial software terms can also deter corporate replication, integration into permissively licensed tools and some artifact distribution workflows. It does not prevent an academic from reading the paper, citing it or independently testing the described idea.

## Manuscript options

| Choice | What readers can do under the grant | Main tradeoff |
| --- | --- | --- |
| CC BY 4.0 | Share and adapt manuscript text and figures, including commercially, with attribution and other license conditions | Broad reuse; no right to demand payment for an allowed commercial reuse |
| CC BY-NC-SA 4.0 | Noncommercial sharing/adaptation under attribution and share-alike conditions | Commercial reuse needs permission; adaptations carry share-alike obligations |
| CC BY-NC-ND 4.0 | Share the unchanged manuscript noncommercially with attribution | Translations and adapted figures generally need additional permission for sharing; commercial publishers may need separate rights |
| arXiv perpetual nonexclusive distribution license | arXiv can preserve and distribute the submission under its terms; other reuse remains subject to copyright and exceptions | Does not automatically authorize a separate Zenodo deposit or broad third-party reuse; Zenodo needs its own rights metadata |

CC BY grants rights in the licensed manuscript, not in a separately licensed engine merely described by it. The paper license should say what included code snippets, if any, it covers. None of these choices creates exclusive rights to the published method. arXiv says the chosen license is irrevocable for a submitted version. Check any intended journal/funder requirements before choosing.

## Code options

| Choice | Commercial use of covered code | Practical fit |
| --- | --- | --- |
| MIT or Apache-2.0 | Allowed under their conditions | Low adoption friction; not suitable if the goal is requiring a commercial code license |
| GPL/AGPL | Allowed, with applicable copyleft duties | Can require source sharing in covered circumstances; not a ban on others profiting, and private internal use is not automatically public disclosure |
| PolyForm Noncommercial plus separate paid commercial terms | Commercial purposes outside the grant require separate permission | Fits the present engine policy and a potential paid implementation license; source available rather than unrestricted open source |
| Custom research-only or proprietary terms | Whatever the carefully drafted agreement permits | More drafting and compliance friction; unnecessary if standard PolyForm already meets the need |

A WinRAR-style arrangement is primarily a software product and payment model. Public evaluation access and paid commercial rights can be offered by contract. Calling a license "shareware" does not create patent-like rights, collect fees automatically or guarantee compliance.

Existing grants matter. Changing a repository's license generally does not revoke rights already validly granted for earlier versions. A later commercial strategy cannot assume that previously permissive code becomes exclusive. The project's full contribution and license history would need review before offering exclusive rights.

## Detection, enforcement and patents

Hidden copying can be hard to discover. Publication, commit history, release archives and retained source evidence can help document a claim; none detects private use automatically. Both copyright and patent rights generally need an owner to identify and pursue infringement. A license is not an automatic payment or monitoring system.

A patent must satisfy the applicable legal requirements, including novelty and an inventive step/nonobviousness; software eligibility is jurisdiction-dependent. Paying filing fees does not establish those requirements. Prior public disclosure can narrow or remove patent options, and grace periods differ. If patent protection becomes a serious objective, have a patent professional review the actual inventions and dated disclosures before further public release. This guide does not assess patentability.

For the stated goal of a credible research record and resume evidence, my recommendation is a standard manuscript license and the existing PolyForm software license. CC BY offers the simplest manuscript reuse. An arXiv nonexclusive grant is another option if retaining broad manuscript permissions matters more than reuse convenience. Keep commercial licensing as an option for a useful implementation; the current pilot results do not establish a market or justify a revenue forecast.

## Decision recorded

The two current manuscripts, their editable sources and author-created figures use CC BY 4.0. The notice and scope are recorded in `LICENSE-manuscripts.txt`. The choice applies to the report and focused paper, including the report's appendices. It does not relicense the engine, research scripts, raw evidence, model weights, tokenizer, source corpora or third-party materials. The engine and research scripts remain under the existing PolyForm Noncommercial terms. A permissive license for a small independent analysis script can help replication without licensing the engine, but no MIT grant has been approved.

## Primary sources consulted

- PolyForm Noncommercial 1.0.0: https://polyformproject.org/licenses/noncommercial/1.0.0/
- arXiv manuscript licenses and version permanence: https://info.arxiv.org/help/license/index.html
- Creative Commons BY 4.0: https://creativecommons.org/licenses/by/4.0/
- Creative Commons BY-NC-ND 4.0: https://creativecommons.org/licenses/by-nc-nd/4.0/
- WIPO patent FAQ, rights, territoriality, enforcement, software, copyright and disclosure: https://www.wipo.int/en/web/patents/faq_patents
- Zenodo record metadata and rights fields: https://help.zenodo.org/docs/deposit/describe-records/

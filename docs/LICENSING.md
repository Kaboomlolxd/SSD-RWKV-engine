# Licensing and network attribution

The first-party engine and research software use the
[SSD-RWKV Engine License 1.0](../LICENSE). It is derived from Apache License
2.0, with an added network attribution requirement in Section 10. The license
header describes the changes. The complete license text governs; this page
is a practical summary.

For a comparison of a possible future GPLv3 or AGPLv3 release, including
which network obligations would change and what JOSS/MLOSS require, see
[Choosing a license for the next engine release](COPYLEFT_OPTIONS.md).

## Commercial use

Commercial use is allowed under the license conditions. You may sell API
access, host inference, modify the engine, and distribute it. Ordinary copy
and distribution obligations in Section 4 still apply. Network services also
have the attribution obligations in Section 10, even when no software copy
is delivered to a customer.

## Hosted services and APIs

Section 10 covers services offered to third parties over a network that use
the engine or a modified version to provide their functionality, including
APIs, inference endpoints, SaaS products, and services offered through an
intermediary. Both free and paid services are covered, including private
customer APIs. Use solely within the operator's own Legal Entity is excluded
from the definition of a Network Service.

Service recipients must be able to find:

- A clear credit naming SSD-RWKV Engine and Jincheng Shen (Kaboomlolxd), with
  the project URL.
- A readable copy of the license.
- The applicable copyright and attribution notices from `NOTICE`.

For a website or app, put the credit and links in an accessible About, Legal,
Credits, or equivalent page linked from the service interface. For an API,
put them in the API documentation or developer portal normally used by
recipients. Those documents must link to a page or endpoint with readable
copies of the license and notices. Recipients of a private service must have
access too; public service documentation must not hide them behind an account.
A repository or file that only the service operator can access is insufficient.

Example credit for a service's Legal page or API documentation:

> This service uses **SSD-RWKV Engine** by **Jincheng Shen (Kaboomlolxd)**.
> [Project source](https://github.com/Kaboomlolxd/SSD-RWKV-engine).
> [License](https://github.com/Kaboomlolxd/SSD-RWKV-engine/blob/main/LICENSE)
> and [notices](https://github.com/Kaboomlolxd/SSD-RWKV-engine/blob/main/NOTICE).

You may host the license and notices on your own service instead of linking
to these upstream copies. Include notices applicable to the version you use,
including applicable third-party notices. The credit must remain available
while the service uses the engine. Section 10 does not require adding the
credit to every API response or generated answer.

The added clause requires attribution and access to license/notices. It does
not require publication of your service's source code or a royalty payment.
Attribution does not imply endorsement.

## License identity and scope

Use `LicenseRef-SSD-RWKV-Engine-1.0` in SPDX-compatible metadata. The additional
requirement makes this a custom license; it must not be labeled `Apache-2.0`.
It is not OSI-approved, so a requirement for an OSI-approved software license
(for example, JOSS eligibility) is not satisfied by this change.

Third-party code, submodules, models, datasets, and other material retain
their own licenses. Manuscripts and author-created evidence expressly
licensed under CC BY 4.0 retain that license.

This change applies to first-party software offered under the new license.
It does not revoke rights already granted for earlier versions. Older paper
PDFs, review exports, and prepared release archives may describe the former
PolyForm Noncommercial license; those are historical snapshots. Consult the
license accompanying the version you use. Rebuilt research packages must
include the corresponding software license and `NOTICE`.

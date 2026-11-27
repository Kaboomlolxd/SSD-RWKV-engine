# Restored figures and prose revision, 15 November 2026

This is an editorial and plotting revision of the combined manuscript.
It adds no native experiments and does not resample numerical evidence.

- All four earlier research plots return to the paper. The paired pilot
  contrast is redrawn with the correct candidate/reference pair.
- Three plots present the existing component, complete-inference and
  16-token shared-session results.
- The engine diagram remains in the design section.
- The prose uses direct descriptions of the measurements, and references
  follow the appendices.

`figure_provenance.json` records the plotting script, source hashes,
coordinates, intervals and output hashes. `manuscript_audit.json` records
the final manuscript files, layout review and compilation checks.

The files in `historical/` are byte-identical copies of the original pilot
summaries, taken from:

- `_local_paper_studies/2026-10-21/round2/evidence/summary.json`
- `_local_paper_studies/2026-10-21/round3/evidence/replication_summary.json`

The earlier endpoint plot selected the first row with candidate
`controls_u8_g32_dense_norm`. That row used all-U8 as its reference and
had mean `-0.1609177`. The row labeled group 32 versus group 128 after
normalization preservation now uses reference `controls_u8_g128_dense_norm`,
with mean `+0.0040072`. No underlying measurement changed.

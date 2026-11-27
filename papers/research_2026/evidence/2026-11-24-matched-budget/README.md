# Matched-budget complete-pack evaluation

The [protocol](protocol.json) was frozen locally before model scoring. It identifies both checkpoints, the compiled native library, runtime code, all candidate files and the [token windows](windows.json). This is a new evaluation by the original authors, not an external replication. The previous paper results were known. The four text files are new to these studies; overlap with pretraining is unknown.

## Reading the results

The [0.1B checkpoint report](small_results.md) is complete. It includes the primary, exact file sizes, window-level effects, KL, top-1 agreement and terminal-state error, plus exploratory leave-one-source-out and exact within-source bootstrap sensitivity. The [0.1B manuscript-build record](small_build_audit.txt) identifies the revision containing that checkpoint's result. For 2.9B, require all four `large_*.json` policy records before interpreting that checkpoint; `large_results.md` is produced from all four. `analysis.json` and `evidence_hashes.json` are created only after all eight runs finish. The final build checks regenerated summaries against the archived originals and checks all 192 window/horizon/policy/checkpoint rows before updating the paper.

## What is paired

- For each checkpoint, **norm** and **control** each store the same number of same-width vectors at source BF16, with grouped U8 (32 elements per group) elsewhere. The control consists of randomly selected, width-matched recurrent vectors, chosen within the corresponding block with a fixed seed; the output normalization budget is assigned to the last block. The exact names are in the protocol. Both record bytes and full aligned weight-file sizes match exactly. This is one comparator, not a sensitivity-optimized competitor or RWKVQuant. **Uniform** grouped U8 and resident **FP16** are additional baselines.
- The fresh windows cover *Emma*, *Moby-Dick*, RFC 9110 and the CPython 3.13 release notes. Source URLs, archive members, text decoding and hashes are in the protocol. The middle 80% of each file is split into three nonoverlapping strata. All configurations score the same 48 observed targets per stratum; a 32-token context is the tail of the corresponding 256-token context. State is reset for every horizon. The denominator is **576 unique targets**, repeated across conditions, not thousands of distinct samples.
- Primary: mean paired next-token negative log likelihood (norm minus control) at 256 context tokens, reported separately for each checkpoint. Negative favors normalization. Secondary: short-context contrasts, the paired change between horizons, and agreement with the resident FP16 reference in target loss, KL divergence, greedy-token agreement and terminal recurrent state. KL is **reference to candidate**; the previous short qualification probe used the opposite direction. The terminal state is after the last **input**, before consuming the final scored target.
- Twelve windows support only descriptive, within-source resampling. Intervals condition on these exact files. Uncertified packs are used only for diagnostic scoring, never promoted to deployment. No new certificate is issued. This study has no timing comparison, application task, verified device reads or external host.

## Bytes actually charged to each policy

| Checkpoint | Policy | Tensor record bytes | Aligned weight-file bytes | Gap/padding bytes |
| --- | --- | ---: | ---: | ---: |
| 0.1B | Uniform U8 | 238,858,896 | 240,226,312 | 1,367,416 |
| 0.1B | Norm or control | 238,902,064 | 240,226,312 | 1,324,248 |
| 2.9B | Uniform U8 | 3,685,090,096 | 3,687,469,064 | 2,378,968 |
| 2.9B | Norm or control | 3,685,464,848 | 3,688,271,880 | 2,807,032 |

At 0.1B, preserving the selected BF16 vectors adds 43,168 record bytes while leaving the aligned weight file unchanged even relative to uniform U8. At 2.9B the increment over uniform is 374,752 record bytes or 802,816 aligned file bytes. The two mixed allocations are exact byte matches at both checkpoints. Metadata, runtime, tokenizer and the native plan file are separate.

## Running it

Use the repository root and the Windows CPU environment described in the previous deployment study. The protocol's Git HEAD is `1d5f64a0fba93ab6c37868d43c80a1bfa0c242d8`. For a checkout at that historical revision, the [engine patch](engine_changes.patch) shows the two local code changes. For byte-identical engine sources, copy the two Python files from the [source overlay](engine_source_overlay.zip) into their relative paths in a fresh checkout. The archive also includes the license and notice in force during the experiment; it does not change either. Both Python entries were checked against the frozen SHA-256 values. Git patches and checkout line-ending conversion alone need not recover those byte identities. Copy the study scripts from this manuscript revision as well. The native fork was at `33fb428712cf64ecc1c11a193036a41fb2ebe71a` with ggml at `c8bd0fee71dc8328d93be301bbee06bc10d30429`; the original Release build used GCC, OpenMP, native CPU instruction selection and no BLAS. The protocol pins the actual DLL hash. A new compiler build or host should be documented as a replication with its own freeze and hashes. Keep several GB of free space for packs and the per-window reference logit/state cache. A native rerun uses fresh work and evidence directories. The default work root is `_local_paper_studies/2026-11-24-matched-budget`; its sibling `2026-11-24-packed-norm` must contain the original two large packs, rebuilt as documented in the [previous study](../2026-11-24-packed-norm/README.md). Do not point a fresh build or prepare command at recorded outputs.

```powershell
$work = '_local_paper_studies/matched-budget-rerun'
$out = 'tmp/matched-budget-rerun'
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/build_budget_packs.py --work $work
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/matched_budget.py prepare --work $work --out $out
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/matched_budget.py run --work $work --out $out
```

For the exact text selection, use source files whose SHA-256 matches the recorded protocol. To avoid changes to upstream URLs, you can place exact file bytes under `$work/text/{emma,moby,http,python}.txt` before preparation. Compare the resulting token windows to the archived ones. Both GGML FP16 binaries, the source checkpoints and the DLL are identified by hash. Neither models nor full texts or reference arrays are distributed as part of the evidence. A plain archive of the code may use different source-file line endings; exact native replay checks the bytes that were actually run.

**Per-checkpoint reporting:** `python papers/research_2026/experiments/report_budget_checkpoint.py <evidence-dir> small` (or `large`) reports the prespecified outcome and secondary metrics for one checkpoint from its four complete records. It rejects missing or unpaired records, wrong reference hashes and failed prefix probes. The independent standard-library checker `python papers/research_2026/experiments/review_matched_budget.py <evidence-dir>` audits the final eight records, their hashes and per-window contrasts. The [weight-space audit](../2026-11-24-budget-weight-error/README.md) is exploratory and separate from the frozen endpoints.

**Offline analysis:** in a fresh directory copy `protocol.json`, `windows.json` and the eight `{small,large}_{fp16,uniform,control,norm}.json` records. Run `python papers/research_2026/experiments/matched_budget.py analyze --out <fresh-directory>` with NumPy installed. It pairs records by checkpoint, window, horizon and target IDs, recomputes means and source-stratified intervals from per-token values, and writes new summary and hash files. It does not require PyTorch or model assets. From the experiment checkout, `powershell -NoProfile -ExecutionPolicy Bypass -File papers/research_2026/experiments/finalize_matched_budget.ps1` runs the final saved-record audit, produces both checkpoint reports, rebuilds and renders the paper, and writes `manuscript_build_report.txt`. It never starts native scoring.

**Scoring path:** the opt-in `score_last=N` argument of the native streaming backend returns the final N chronological logit rows of a known input sequence. The input is context followed by all but the last target; the first returned row predicts the first scored target. Every packed run checks three interior/end rows against independent prefix replays on a fixed four-token probe. Ordinary generation continues to request only the final logit vector.

## Final two-checkpoint audit

Both checkpoints and all policies completed. See the [2.9B checkpoint report](large_results.md), [paired analysis](analysis.json), [record hashes](evidence_hashes.json) and [independent rebuild audit](manuscript_build_report.txt). The [subsequent calibrated comparison](../2026-11-24-calibrated-allocation/RESULTS.md) tests a different equal-byte competitor.

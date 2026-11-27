# Execution recovery, 24 November

At the start of the follow-up, the original driver and its finalizer were no longer running. Four complete small-checkpoint records and the complete large FP16 reference were on disk. No large packed-policy result file existed. The cause of the stop was not determined. No complete record was replaced.

The remaining three large policies use the same frozen `matched_budget.run`, native DLL, pack hashes, tokenizer, windows and FP16 caches. The [recovery wrapper](../../experiments/resume_original_budget.py) adds per-window checkpoints in the **local** work directory. If interrupted, it slices both the remaining windows and the corresponding reference rows at the same boundary, and validates the complete 24-row ordering before publishing each policy's result. Each restarted process repeats its native prefix probe. The study measures prediction quality, not time; runtime variation during recovery cannot be interpreted as a benchmark. The optional local interleave flag allows the separate 0.1B calibrated native diagnostic to run between completed original policy jobs; the original and follow-up native runs remain sequential. No timing comparison is made. The parent finalizer reanalyzes all eight completed raw records from scratch.

After confirming that no existing original or recovery process is active, resume missing work from the repo root with:

```powershell
.venv-cpu/Scripts/python.exe -u papers/research_2026/experiments/resume_original_budget.py
```

The distinct calibrated-allocation study has its own protocol, candidate packs and scores; see [its study record](../2026-11-24-calibrated-allocation/README.md).

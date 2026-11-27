# Native embedding selection across prompt length and diversity

## Design

The earlier FIFO experiment established an embedding allocation failure at
3.5 GiB and a matched private commit effect at 5 GiB. This extension asks
whether the row path handles longer prompts at a lower cap, and how much
the measured time is attributable to selecting embedding rows.

The six-cell schedule uses the same 2.9B grouped-U8 mmap pack, native plan,
guarded library, packed vocabulary head and four configured CPU threads.
Each fresh process performs one eight-token warmup and four independent
requests. Prompts contain 32 or 256 IDs and either four distinct IDs
repeated in order or all distinct IDs. Each request generates two tokens.
The test substitutes the frozen ID sequence where the tokenizer normally
returns its IDs, then calls the ordinary engine generation API. Prompt
order and 5 GiB arm order are reversed in the second round. The 3 GiB
row trials test feasibility without a 3 GiB dense control.

The embedding timer wraps the lookup; computing the embedding digest is
outside that timer and inside overall prefill. The Job cap applies to
private commit. Working set includes file-backed pages. Provider bytes
are logical accounting, not page faults, device bytes or installed RAM.
This synthetic prompt design isolates length and diversity; it does not
evaluate natural-language quality or establish a production latency.

## Result

All six processes completed. At 3 GiB the two row runs used 2.737 GiB of
peak Job private commit and about 4.29 GiB of working set. At 5 GiB, the
matched median peaks were 3.740 GiB for dense and 2.738 GiB for rows,
a 26.8% reduction. The 24 measured requests agreed by prompt on embeddings,
generated token IDs, final logits and recurrent state. The warmup outputs
also matched. After warmup, the row arm accounted for 3,200 additional
logical bytes per distinct prompt ID and per generated row read.

The twelve 256-token prefills took 98.9 to 166.9 seconds; the prompt lookup
wrapped by the timer took 1.04 to 74.69 ms, at most 0.054% of the paired
prefill. The absolute times describe this configuration. The mixed
matched timings and the small cohort do not establish a speedup.

## Reproduce

With the exact pack, plan and guarded library described in the frozen
protocol and reproduction guide, run one cohort at a time:

```powershell
$py = '.venv-cpu/Scripts/python.exe'
$exp = 'papers/research_2026/experiments'
$study = 'tmp/native-embedding-context-reproduction'
& $py "$exp/native_embedding_context.py" prepare --out $study
& $py "$exp/native_embedding_context.py" run --out $study
python "$exp/review_native_embedding_context.py" --folder $study
```

For the original frozen data, omit `--folder`. The auditor requires all
six raw JSON/log pairs. It verifies both sources of the event stream,
checks exact output and per-lookup digests, and reconciles the incremental
post-warmup provider bytes in the matched comparisons. All runs, including
failures, belong in the archive.

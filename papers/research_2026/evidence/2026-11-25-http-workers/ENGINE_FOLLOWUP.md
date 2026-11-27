# Engine follow-up from the HTTP study

## Corrected token usage accounting

The process-worker bridge generates tokens through `InferenceEngine.generate_tokens()`. That API returned exact token IDs but did not populate `metrics.tokens_generated`. Consequently the OpenAI `usage.completion_tokens` field and server-wide token counter were zero for successful worker-backed completions. `InferenceEngine._generate_tokens_with_scope` now records the returned list length before final metrics are emitted.

The corrected HTTP study verified the behavior end to end: 45 measured requests per worker configuration each report four tokens; server totals including warmup are 184, 188 and 196 for 1, 2 and 4 workers. Failed and rejected counts remain zero. The raw pre-fix pilot is retained and excluded.

## Recalibrated ChatRWKV CPU memory estimate

The HTTP pool's manifest estimate was 551,946,752 bytes per ChatRWKV worker. The measured worker RSS values at 1, 2 and 4 workers were 1,034,022,912; 1,010,372,608; and 1,005,006,848 bytes at their respective medians. The default estimate was low by 1.83x at the median in this experiment.

For CPU ChatRWKV, `estimate_worker_memory` now uses a 768 MiB runtime-overhead allowance instead of 256 MiB. On the measured pack, the resulting per-worker estimate is 1,088,817,664 bytes, about 1.08x the measured median. Other backends and devices retain the previous allowance. This is a conservative admission estimate from one local profile, not an enforced RSS ceiling. A production memory guarantee still needs independent hosts, more pack sizes, and a measured total-process budget under concurrent load.

The HTTP study's source hashes are in its `audit.json`; this code change was made after that run and is evaluated against its saved RSS record.

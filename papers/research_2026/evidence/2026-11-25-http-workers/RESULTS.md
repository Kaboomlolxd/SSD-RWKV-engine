# HTTP worker-pool concurrency and memory

## Results

The engine served the real 0.1B RWKV-7 BF16 pack through its local OpenAI-compatible completion API. Three synchronized waves were run at each of 1, 2, 4 and 8 simultaneous requests, with 1, 2 or 4 spawned ChatRWKV CPU workers. Every completion was greedy and capped at four new tokens.

All 36 waves completed with exact output text parity across worker counts. The server reported four generated tokens for every measured request, and its aggregate token counter matched the 45 measured requests plus each configuration's warmup requests. There were zero failed or rejected requests.

| Concurrent HTTP requests | 1 worker tok/s | 2 workers tok/s | 4 workers tok/s | Best observed setting |
|---:|---:|---:|---:|---|
| 1 | 1.09 | 1.00 | 1.01 | 1 worker |
| 2 | 1.29 | 1.86 | 1.72 | 2 workers |
| 4 | 1.27 | 1.74 | 2.20 | 4 workers |
| 8 | 1.36 | 1.83 | 2.03 | 4 workers |

For four concurrent requests, four workers increased aggregate throughput 1.73x over one worker and reduced p95 client latency from 12.67 to 7.84 seconds. For eight requests, four workers increased throughput 1.49x and reduced p95 client latency from 23.48 to 16.35 seconds. Scaling was sublinear. Four workers did not help one request; two workers gave the best observed throughput for two requests.

| Workers | Startup to healthy (s) | Worker RSS median (GB) | Worker RSS total (GB) | Queue wait p95 (ms) | TTFT p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.57 | 1.034 | 1.034 | 19,235 | 561 |
| 2 | 6.03 | 1.013 | 2.023 | 13,052 | 830 |
| 4 | 8.04 | 1.005 | 4.025 | 7,900 | 1,406 |

Four workers cut service-wide p95 queue wait by about 59% relative to one worker. The p50 time to first token rose as worker count increased, consistent with CPU contention while queueing fell. Workers each used about 1 GB RSS. At eight concurrent requests, the throughput gain from four workers came with about 3 GB additional worker RSS compared with one worker.

## Engineering finding and correction

The first complete pilot returned `completion_tokens: 0` from the OpenAI response and zero from the server token counter despite successful four-token generation. The worker bridge uses `InferenceEngine.generate_tokens()`, whose metrics did not set `tokens_generated`. We fixed the request boundary to set the count from returned token IDs and reran the study. The pre-fix pilot is preserved as [results-pre-token-metric-fix.json](results-pre-token-metric-fix.json) and excluded from the tables. The corrected run reports 184, 188 and 196 generated tokens including warmup for 1, 2 and 4 workers.

The default manifest estimate was 551,946,752 bytes per worker, while observed median RSS was 1,010,371,584 bytes. That is an underestimate by a factor of 1.83 on this ChatRWKV CPU profile. We raised the default ChatRWKV CPU overhead allowance from 256 MiB to 768 MiB. The updated estimate is 1,088,817,664 bytes per worker, 1.08x the observed median. This is a local calibration, not a hard process-memory cap. See [ENGINE_FOLLOWUP.md](ENGINE_FOLLOWUP.md).

## Scope and reproduction

The frozen protocol is [protocol.json](protocol.json). Raw waves, `/health` snapshots and Prometheus metrics are in [results.json](results.json), with the independent check in [audit.json](audit.json). Logs from the corrected run are `server-workers-{1,2,4}.log`.

The study uses one Windows 11 CPU host (Intel Core Ultra 7 258V), one standard RWKV-7 0.1B checkpoint, one backend and warm host file cache. It measures synchronized arrivals, four-token outputs and non-streaming HTTP completions. It does not measure physical SSD traffic, long generations, persistent chat sessions, arrivals over time, streaming TTFT by prompt, energy, internet-facing deployment, or another host. RSS is per worker, not total system memory or a memory-limit guarantee. Percentiles are descriptive, not an SLO.

From the repository root, with the identified local checkpoint and pack:

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/http_worker_scaling.py
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/audit_http_workers.py
```

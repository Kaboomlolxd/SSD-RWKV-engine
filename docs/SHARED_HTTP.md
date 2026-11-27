# Shared HTTP completions

The local HTTP service can group independent greedy completions so one
ChatRWKV CPU engine reuses layer weights across requests in a group. The
default remains the independent worker pool. Build the 0.1B dense pack
from the retained checkpoint before opting in. This example assumes the
[ChatRWKV setup](../README.md#quick-start) is already in place:

```powershell
$checkpoint = '.\test_model\rwkv7-g1d-0.1b-20260129-ctx8192.pth'
$pack = '.\rwkv7-0.1b.pack'
rwkv-ssd-pack --input $checkpoint --output $pack --model-family rwkv7 --pack-codec none
python -m app.serve --model $pack --checkpoint $checkpoint --backend chatrwkv `
  --mode streaming --decode-disk-cache 0 --greedy --shared-batch-size 4 `
  --shared-batch-wait-ms 120 --max-queue 16
```

Send a string prompt and a positive `max_tokens` to `/v1/completions`.
Streaming, sampling, chat requests, explicit system prefixes and session
continuation are unavailable in this mode. Use the worker pool for those
features. Shared serving runs one engine on CPU and requires a loaded
RWKV-7 backend that advertises batching.

## Request profiling metrics

The service keeps a bounded rolling sample of request-stage latencies and
exposes p50, p95, mean, and sample count through `/health` and Prometheus
`/metrics`. Stages include HTTP body read/decode/JSON parse, prompt handling,
admission, scheduler wait, engine or worker dispatch, and response encoding
and writing. Engine metrics also report residency retiering, setup, prompt
tokenization, backend execution, prefill, decode, TTFT, and finalization.
Nested timings overlap: prompt tokenization is part of setup, and service
dispatch includes engine work. Compare each stage over multiple requests and
do not add the nested values as though they were separate slices of wall time.

The queue is bounded. It collects adjacent requests in arrival order when
they have equal output limits. It stops waiting when the group fills, a
different output limit reaches the front, or the oldest request's wait
expires. An isolated request uses ordinary singleton generation. The
option `--shared-batch-size 1` serves each request individually through
the same queue, without any collection wait. Set
`--shared-batch-wait-ms 0` to group only requests already waiting when the
engine can take another group. The
configured wait is for collecting requests while the engine is available;
waiting behind an active generation can take longer. An elapsed client
deadline discards a queued request or its result. A running shared batch
can continue until it finishes, so a timeout does not immediately free the
execution lane. This is static microbatching, with no mid-decode arrivals.

The response's usage counts belong to that request. `shared_batch_id`,
`shared_batch_size` and `shared_batch_provider_bytes` describe the whole
group; count provider bytes once per batch ID per service process. They
are logical bytes at the engine layer. There is no time-to-first-token
comparison for this non-streaming path. Compare actual completion latency
and peak resource use on your workload before choosing a batch policy.

# Serial, shared and replicated engines on the same HTTP trace

This follow-up compares three policies through the production
`/v1/completions` endpoint: one ordinary worker, one in-process shared
engine, and four independent workers. Each condition uses the same 0.1B
RWKV-7 G1D BF16 pack, ChatRWKV CPU backend, two library threads per engine,
and a fresh process tree inside a 6 GiB Windows Job private commit cap.
Four workers can use more aggregate CPU parallelism. This is a comparison
of operator choices at the same per-engine thread setting, not a comparison
at identical total CPU time or core allocations.

The workload issues twelve independent local HTTP requests over 12.5
seconds, with unequal prompts and five- or eight-token limits. It includes
a mix of overlapping and staggered submissions. The shared policy admits
adjacent equal-budget requests to batches of up to four, with a 120 ms
collection wait after the oldest waiting request arrives. It uses ordinary
singleton generation for a batch of one. The controller warms each server
with four two-token requests before starting the measured workload.

The audit compares decoded response text, prompt and completion usage,
arrival time, Job assignment and cap statistics. Request latency is measured
at the client from issue to completion. Logical provider bytes for each
shared group are recorded once using the server's batch ID; this is not a
physical SSD measurement. Report variation across complete traces; requests
sharing a trace are not independent replicates for cross-host inference.
This study does not exercise SSE delivery, session continuation, sampled
decoding, continuous batching or service-level commitments.

## Audited results

All 108 requests finished with identical text and token usage at matched
positions. Each trace produced 78 measured tokens. There were no timeouts,
rejections or Job memory-limit messages. All four spawned workers were in
the capped Job in each four-worker cell. The measured groups were five
pairs and two singleton calls in all shared traces.

| Policy | Median trace (s) | Trace range (s) | Median peak commit (GiB) | Logical bytes per trace |
| --- | ---: | ---: | ---: | ---: |
| One worker | 74.82 | 72.30–74.96 | 1.202 | 16,325,775,360 |
| Shared queue | 45.40 | 45.08–48.70 | 1.019 | 9,795,465,216 |
| Four workers | 35.78 | 18.40–36.45 | 4.125 | 16,325,775,360 |

The faster four-worker repeat remains in the analysis. A small fixed trace,
one host and uncontrolled cache state cannot establish a tail latency target
or explain that within-policy variation. The portable `review-audit.json`
includes the per-trace medians and p95 values, which are descriptive.

See the [pilot record](../2026-11-25-http-shared-trace/README.md) for the
initial startup failure and why it was excluded. The fixed workload and
file identities are in `protocol.json`. The measured raw cells are named
`<replicate>-<mode>.json`, with companion logs. Run from the repository root
with the recorded model and verified pack at the paths used by the runner:

```powershell
$out = 'tmp/http-shared-reproduction'
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/http_shared_trace.py prepare --out $out
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/http_shared_trace.py run --out $out
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/http_shared_trace.py analyze --out $out
```

Use an idle machine and run only one benchmark at a time. The driver runs
on 64-bit Windows and controls only the service tree it starts.

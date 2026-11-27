# Device read bytes during matched 2.9B generation

Three fresh paired trials of native streaming use the same 2.9B grouped-U8
pack, plan, packed head, prompt, four configured threads and aligned reader.
The reader uses the same calls, buffer alignment and copying in both arms.
The direct arm opens the immutable weight file with `FILE_FLAG_NO_BUFFERING`.
Each condition warms the pack with ordinary reads and warms generation with
a separate, one-token prompt. The measured request emits five tokens.

| Pair | Buffered device bytes | Direct device bytes | Buffered s | Direct s |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 20,022,784 | 19,623,803,904 | 40.67 | 38.10 |
| 1 | 2,531,328 | 19,623,691,776 | 32.43 | 39.05 |
| 2 | 7,897,088 | 19,659,593,728 | 33.70 | 37.34 |

Every measured request emitted the same five token IDs and reported
19,621,773,312 logical bytes. The aligned reader made 4,800 calls and
returned 19,622,363,136 bytes per request. The direct result tracks that
aligned total within 0.2%. The device-wide counter includes unrelated
reads, with 0–2,185,216 bytes during the three-second idle intervals.
Timing was faster for direct reads in one pair and slower in two.
These are end-to-end times for one workload with warmups. This sustained
device traffic control does not isolate physical-media latency or model a
host whose file cache cannot hold the pack.

`protocol.json` identifies the inputs. The earlier [setup
pilot](../2026-11-25-generation-io/README.md) stopped before measured
generation in all six cells. This cohort checks packed-head activation
after it has been initialized by generation. The portable auditor
recomputes raw deltas, timing and output identities from the JSON and logs.

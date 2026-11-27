# Same-process, zero-wait HTTP queue control

The 12-request arrival trace and 0.1B BF16 pack are identical to the earlier
same-endpoint study. This control keeps the queue, engine count, configured
library thread count, 6 GiB Windows Job private commit cap, and collection
delay constant. Only the maximum group size changes. Each of the three
paired trials starts fresh and uses four identical sequential warmups.

| Replicate | Queue 1 final response (s) | Queue 4 final response (s) | Ratio |
| ---: | ---: | ---: | ---: |
| 0 | 67.53 | 47.51 | 1.42 |
| 1 | 60.23 | 48.02 | 1.25 |
| 2 | 61.12 | 47.45 | 1.29 |

The median final response time fell from 61.12 s to 47.51 s; the
median of the paired ratios was 1.29. Within-trace p95 latency had
medians of 47.62 s and 33.87 s. The grouping policy reused weights across
four pairs per trace, reducing logical provider bytes from 16.33 GB to
11.43 GB in every pair. Median peak private commit was 1.019 GiB under
both arms. All 72 measured responses matched decoded text and usage at
their corresponding positions. There were no failures or cap messages.

The protocol and raw responses remain separate from `review-audit.json`.
Run `experiments/review_http_queue_control.py` to recalculate the result
from those records without model inputs. The configured CPU thread count
is held constant; background CPU load and OS file cache are uncontrolled.
Logical bytes are not device counters, and the arrival trace does not
provide a general service latency or concurrency guarantee.

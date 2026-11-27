# Time to first token with exact recurrent prefix reuse

Each round loads a fresh Windows CPU engine, warms it, and primes one memory
cache entry using a different question that shares the same instruction.
Then the round measures the identical question with caching disabled, an
empty cache, and a warm cache. The smaller model covers all six arm orders;
the larger uses three rotations, with each arm tested once in each position.
The two questions contain 88 and 92 input IDs, with 80 reusable IDs. Every
measured request generates two greedy tokens. Startup and priming are reported
separately. Raw `TRIAL` log lines and the frozen protocols are retained.

| Checkpoint | Rounds | Median first token, disabled | Cold | Warm | Median paired disabled / warm (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1B BF16 | 6 | 8.41 s | 9.01 s | 1.44 s | 5.93 (4.84–6.77) |
| 2.9B grouped U8 | 3 | 50.99 s | 48.59 s | 5.14 s | 9.64 (7.53–9.97) |

The audits check matching generated IDs, final logits and state, the expected
cache hits, matching leading prompt IDs, and exact cold-versus-disabled
logical provider traffic in every round. Warm requests still load weights
for their suffix. The small warm requests requested the same logical bytes
as the uncached arm; the larger saved 73,600 logical bytes in each
round. A cached entry held 2,433,024 bytes at 0.1B and 21,626,880 bytes at 2.9B.
Peak process counters are cumulative. Cold elapsed time changed in both
directions on the smaller model; equality of logical bytes is not equality of
latency. These results cover two questions on one host, with the cache already
primed for the warm arm. They do not estimate production hit rate, disk
traffic, persistent caching, tail latency or HTTP behavior.

Recompute both audits with `experiments/review_native_prefix_timing.py --folder`
pointing to `small` or `large`. See the reproduction guide for fresh runs.

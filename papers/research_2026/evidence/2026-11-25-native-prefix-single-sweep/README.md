# Capture a reusable prefix state in a single weight sweep

The first token-safe prefix candidate evaluates the prefix and suffix
in separate passes on a cache miss. This is correct for the tested
models but adds a second provider sweep and a discarded vocabulary
projection. The staged alternative captures a recurrent state vector for
each layer at the prefix cut while that layer's weights are already
active. It then completes the suffix in the same layer before advancing
to the next layer. State can be captured through either the sequence or
single-token layer ABI. The engine scores the vocabulary after the last
input token only.

The alternative stores one additional full recurrent state on a cache
miss. As an indication of cost, the 2.9B model's flat state has 5,406,720
FP32 values (20.625 MiB). The embedded slice is reusable only if it
matches the actual leading token IDs produced for the whole new request.
This version retains the cache key policy of the first token-safe
candidate. The exact staged source was promoted to the main engine after
both model replays passed. Earlier memory and throughput studies retain
their original source identities.

The small and large protocols replay the same prompts and order as the
two-pass candidate. The primary comparison is whether every cold call
uses the same logical provider bytes as the cache-disabled request while
all observed outputs match. Warm and no-match controls remain in the
trace. Fixed-order timing is descriptive; across-record timing is not a
counterbalanced comparison. Peak memory and cross-process persistence
need separate validation before claiming an operational tradeoff.

## Saved outcomes

All compared requests matched across both implementations and both model
traces by prompt on token IDs, final logits and state. The cold path in the
first candidate added 181,397,504 logical provider bytes in each 0.1B
comparison. It added 3,270,301,952 and 3,270,295,552 bytes in the 2.9B
comparisons. The single-sweep path added zero bytes in each of those four
comparisons against the matching disabled-cache request. All recorded
case-level values and raw hashes are in `review-audit.json`.

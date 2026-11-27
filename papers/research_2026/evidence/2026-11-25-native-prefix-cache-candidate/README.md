# Token-safe native prefix reuse candidate

This study asks whether RWKV-7 can reuse the recurrent state of a long
system prompt while evaluating the same token sequence as the uncached
engine. RWKV's World tokenizer can choose a token that spans a text join.
The legacy native path encoded the two pieces separately and inserted token
0 when the suffix was empty.

`tokenization-protocol.json` freezes the real tokenizer and vocabulary,
the partition helper and seven deliberately chosen prompt pairs.
`tokenization-result.json` records the IDs. The legacy path changed the
encoded request in six of seven diagnostic cases. This is a regression
finding, not an estimate of incidence. The candidate kept the full ID
sequence in all seven. It cached only a shared leading token sequence and
left the last real token for scoring. In one merge case there was no safe
prefix, so the candidate would evaluate the whole request.

`rwkvcpp-prefix-cache.patch` is staged against the measured engine source.
It applies to the native layer-streaming system-prefix path and uses
`rwkv_ssd/runtime/token_prefix.py`. Old text keys are not used by this
candidate. Its timer includes prefix creation when the cache is cold.
The staged backend has not been promoted to the main engine.

The `small/` and `large/` protocols freeze a three-token replay using the
0.1B and 2.9B packs. Each warmed process compares plain, cold and warm
requests, including a second question with the same context, an empty suffix
and a boundary with no reusable tokens. The replay checks real generated IDs,
final logits and recurrent state; the saved-data audit also reports elapsed
prefill, first token time and logical provider bytes. These are fixed-order
mechanism checks. Performance claims require reviewing the completed records
and a subsequent counterbalanced timing study.

Both replays completed. The audit verified six contrasts per model with
exact generated IDs, final logits and state. The staged cache skipped
80 of 88 or 92 input tokens on the two requests sharing the instruction.
On the 2.9B model, warm time to first token was 4.61 and 6.72 s versus
44.63 and 45.91 s with no cache in this fixed order. Warm requests still
needed one weight sweep for their suffix, so their logical provider
traffic differed by just 73,600 bytes (embedding rows). On the cold
second-question request, creating the prefix used 3,270,301,952 extra
logical bytes and took 78.91 s to first token. The 0.1B cold path added
181,397,504 bytes. These costs motivated the [single-sweep alternative](../2026-11-25-native-prefix-single-sweep/README.md).

```powershell
python papers/research_2026/experiments/review_native_prefix_replay.py --folder <completed-model-study>
```

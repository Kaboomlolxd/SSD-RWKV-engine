# How much of the native planning file describes the model?

The streaming backend still opens a complete native checkpoint and uses its tensor descriptors to initialize the layer plans. We measured the partition of each FP16 container into headers/names and tensor value bytes. The [counts](native_header_inventory.json) include the 24-byte file header, every tensor's type, rank, dimensions and exact name. The metadata hash covers those bytes in file order. There is no distribution of tensor values here.

| Input | Native tensor records | Header/name bytes | Full native file bytes |
| --- | ---: | ---: | ---: |
| 0.1B | 339 | 13,164 | 382,437,228 |
| 2.9B | 899 | 35,404 | 5,898,633,804 |

Native conversion folds or transforms some tensors, so these record counts differ from the runtime pack's source tensor counts. The script walks both complete files, checks that computed spans exactly partition the file, and seeks over values. Model identities are in the sibling [matched-budget protocol](../2026-11-24-matched-budget/protocol.json). Reproduce with Python's standard library from the repository root:

```powershell
python papers/research_2026/experiments/plan_inventory.py test_model/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin test_model/rwkv7-g1g-2.9b-20260526-ctx8192-FP16.bin
```

The format result does not demonstrate that the engine runs from 35,404 bytes of auxiliary data. A future descriptor needs framing, validation and a binding to the **specific** pack and conversion semantics. Reject it for resident or unsupported execution modes. Compare a fresh installation with and without the original FP16 file present, confirm identical tokens/logits/state on the same packed path, and include descriptors, metadata, libraries and tokenizer when reporting installed size. Do not translate file sizes to RAM or speed claims.

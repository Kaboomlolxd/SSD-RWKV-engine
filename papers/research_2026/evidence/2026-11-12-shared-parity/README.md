# Every-session batch diagnostic

The protocol was frozen before this new diagnostic, after the October timing
results were known. The experiment compares the existing `generate_batch`
path for singleton and shared calls on four fixed 0.1B prompts, with 16 output
tokens. Batch sizes one, two and four give seven session comparisons and
112 predicted-token positions. Repeated prompts across batch sizes are not
independent examples.

Wrappers copy every returned session state and logit array at the native
prefill and decode boundaries. They also retain generated token IDs. Model
arithmetic and output values are unchanged, and no instrumented timing is
used as a performance result. This captures every internal session because
the public backend retains only the first session's continuation state
after a batch.

All inspected state bytes and generated token IDs match their singleton
reference. Logits are finite, with maximum absolute difference
0.00003814697265625 and maximum relative L2 difference
0.0000003308186060979508. They are not byte-identical. The record retains
every position's hashes and numerical errors. This supports internal state
isolation for the tested fixed batches. It does not qualify external
multi-session continuation, arbitrary prompts or a production service.

```powershell
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_session_parity.py prepare --output-dir tmp/shared-parity-new
.venv-cpu/Scripts/python.exe papers/research_2026/experiments/shared_session_parity.py run --output-dir tmp/shared-parity-new
```

`protocol.json` identifies the inputs and frozen runner. `results.json`
contains the complete diagnostic and its protocol digest. No original state
snapshots are required for a native rerun.

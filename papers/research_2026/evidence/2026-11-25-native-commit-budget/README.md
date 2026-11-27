# Native CPU inference under a Windows private commit cap

This study measures whether a fixed workload completes after the Windows
kernel applies an aggregate Job Object commit cap. It compares four native
configurations of the same 2.9B RWKV-7 G1G source checkpoint. Resident FP16 and
Q4_K use different native files. The two streaming modes use the same
production U8 g32 pack, native plan and mmap path, with only the vocabulary
head representation changed. All configurations use four CPU threads.

The worker joins the capped Job before importing the engine. Once loaded,
three greedy requests arrive at offsets 0, 2 and 4 seconds and run FIFO in a
single lane with a fixed 12-token output budget. Each of the 12 cells is a
fresh worker and a single trace. Cache state is uncontrolled. The primary
outcome is completion of all requests, using the correct path, with zero
exit status and no observed job memory limit notification. Raw worker logs
include stages, errors, counter snapshots and output token IDs. The cap is
on private commit; file-backed working set and the controller are outside
it, so this does not measure whether a given amount of installed RAM fits.

## Reading the measurements

| Baseline configuration | 3.5 GiB | 5 GiB | 9 GiB |
| --- | ---: | ---: | ---: |
| Resident FP16 | Failed | Failed | 7.524 GiB |
| Resident Q4_K | Failed | 4.148 GiB | 4.148 GiB |
| Streamed U8, dense vocabulary head | Failed | 4.382 GiB | 4.382 GiB |
| Streamed U8, packed vocabulary head | Failed | 4.061 GiB | 4.061 GiB |

Numerical cells are the observed peaks for completed traces. At both 5 and
9 GiB, changing the vocabulary head preserved all 36 output IDs. Across
caps, successful runs of each identical configuration also matched. At
5 GiB the packed-head process alone reached a 5.20 GiB peak working set.
This illustrates why a private commit budget and physical footprint answer
different deployment questions. At the 3.5 GiB cap, both streamed paths
failed on a 640 MiB grouped-U8 cast, resident Q4_K failed on a 20.6 MiB
state copy, and resident FP16 failed during CPU weight allocation.

Successful-cell peaks are reported alongside completion. For some failed
cells, Windows reports a peak counter above the cap alongside a memory limit
message and allocation failure. The raw value is retained and is not treated
as admitted memory. A Job limit diagnostic is separate from the child exit
code. Output comparisons are exactly matched token IDs where stated;
the trace does not score downstream accuracy or check final logit parity.
The two resident representations provide deployment alternatives rather than
an isolation of the effect of streaming alone. Three queued requests do not
estimate a p95 or qualify a service-level objective.

## Files and reproduction

- `protocol.json` fixes the assets, cap and trace order; `*-*.json` and
  matching `.log` files retain all outcomes, including failures.
- `analysis.json` audits cap success, request order, token counts and
  timing consistency; it also reports token parity across caps and heads.
- `rwkvcpp-allocation-guard.patch` is the candidate C++ change, applied
  separately after the [native plan source patch](../2026-11-25-native-plan/rwkvcpp-native-plan.patch).
  It is not part of the baseline library.
- `grouped-u8-decode.patch` is the isolated candidate Python change. The
  original `pack_codec.py` SHA-256 is
  `5d88225ed497fe38a11b7db3c05b8c2ea65f45a35d6ce488e963d606141a6235`.

To audit saved data without a model, copy the protocol, 12 trial JSON files
and 12 worker logs to a fresh directory, then run:

```powershell
python papers/research_2026/experiments/analyze_native_commit_budget.py --folder <copied-evidence-directory>
```

The script writes a new `analysis.json` and refuses to overwrite prior
output. See the [reproduction guide](../../REPRODUCE.md) for native runs.

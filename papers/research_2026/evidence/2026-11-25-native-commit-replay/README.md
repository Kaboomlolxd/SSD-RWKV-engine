# Replay after reducing decode scratch and guarding native allocation

We replay both U8 streaming configurations at 3.5 and 5 GiB and resident
FP16 at 3.5 GiB. The workload, controller, source checkpoint, pack and CPU
configuration are unchanged. The candidate casts grouped U8 values directly
into their float32 destination, preserving the multiply and add order. A
separate native patch checks weight-buffer allocation and cleans up a failed
initializer. The two source patches are recorded in the [baseline evidence
directory](../2026-11-25-native-commit-budget/README.md).

The new decoder agrees byte for byte with the old NumPy expression in eight
recorded cases, including an empty input, a partial group and a constant
group. Neither streaming variant completes at 3.5 GiB. The earlier 640 MiB
cast diagnostic disappears; both candidate worker logs end during the first
request after an OS memory limit notification and a Windows access-violation
exit status. These records do not identify the later failing allocation.
Resident FP16 still cannot load at 3.5 GiB, but now emits the requested
5,928,038,400-byte CPU model-buffer size and raises a Python exception
instead of ending in a native access violation. This verifies the guarded
CPU weight allocation path on one case, not every allocation in the engine.

At 5 GiB both streamed paths complete again and match all 36 output token
IDs against their own baselines. Job peak for the packed-head replay fell
from 4.061 to 3.740 GiB; the dense-head value stayed at 4.382 GiB to three
decimals. The snapshot counters cannot isolate the contribution of the
decoder change to lifetime peak. Packed-head process working set remained
5.20 GiB. These results come from one replay per cell and support no
claim about the minimum feasible cap or faster inference.

`protocol.json` pins the candidate DLL and source digests to the baseline
protocol. `codec_parity.json` records the numerical probe; each JSON/log
pair preserves the candidate result and the original failure details.
`analysis.json` compares completion, successful token parity and errors.
Failure peaks are retained as raw counters; they are not admitted memory
or evidence of a successful reduction. Timing is descriptive.
The analysis fields named `*_access_violation` search the worker log for
that text; the two 3.5 GiB streaming failures instead report status
`3221225477` (`0xC0000005`) in their raw JSON without that text.

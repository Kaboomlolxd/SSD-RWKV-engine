# Aborted shared HTTP pilot

This directory preserves the initial frozen protocol, the completed serial
trace and the unsuccessful shared-mode startup. The new service verified
the loaded model's advertised capabilities before accepting requests. The
ChatRWKV adapter had an existing shared generation implementation, but its
capability report did not advertise it, so the new mode refused to start.
The controller was stopped during the first four-worker cell; the file for
that cell is a partial log, not a completed trial.

The capability declaration was corrected to require a loaded RWKV-7 model
and pipeline. The workload was then rerun in a separate directory with a
new protocol and unique batch IDs for correct provider accounting. The
pilot timings and partial results are excluded from comparisons.

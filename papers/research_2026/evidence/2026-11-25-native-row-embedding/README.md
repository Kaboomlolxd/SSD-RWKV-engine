# Native grouped-U8 embedding row lookup

The 2.9B U8 pack stores a 65,536 by 2,560 embedding. The previous packed-head
path reconstructed the full embedding, passed it through its BF16 dtype,
and retained it in FP32. The candidate reads scales and quantized values for
the requested rows and performs the same conversion on those rows. Both paths
use the same guarded native DLL, single-file mmap pack, native plan, packed
vocabulary head, four configured compute threads, and three-request FIFO
trace at two Windows Job private commit caps.

| Private commit cap | Dense embedding | Packed row lookup |
| --- | --- | --- |
| 3.5 GiB | 0/2 traces complete | 2/2 complete; about 2.738 GiB peak Job commit |
| 5 GiB | 2/2 complete; 3.740 GiB median peak Job commit | 2/2 complete; 2.738 GiB median peak Job commit |

Both dense failures occurred while loading initial global tensors. Each
received a Job memory limit notification. Python's fault stack ends in the
grouped-U8 embedding decode at the BF16 conversion, after the earlier
redundant cast was removed. The failed cells' Job peaks can include an
attempted allocation above the cap; the table compares successfully
admitted peaks. The six completed traces matched all 36 corresponding
token IDs and the final logit and recurrent-state hashes at all three
request boundaries. Process working set for the row path reached about
4.29 GiB at the lower cap. Mapped pages account for part of working set,
so the result does not imply physical RAM below 3.5 GiB.

The eight attempted cells, source and asset identities, raw logs, and
timings remain in this directory. Recompute the table with the saved-data
auditor from the repository root:

```powershell
python papers/research_2026/experiments/review_native_row_embedding.py
```

Timing depends on the host, workload, file cache and the number of
distinct token IDs. The row path is opt-in. No speedup or general
minimum memory requirement is claimed.

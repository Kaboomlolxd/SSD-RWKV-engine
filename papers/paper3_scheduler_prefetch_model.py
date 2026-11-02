"""Recompute the illustrative scheduler table in paper 3."""

from math import isclose

baseline_sweep_s = 1.25
baseline_tokens = 1.0
mtp_rows = [("Baseline", 1.00), ("StateRoll k=2", 2.29), ("StateRoll k=6", 2.07), ("Tree k=4,b=3", 4.51), ("Tree k=6,b=3", 5.08)]
for name, accepted in mtp_rows:
    tok_s = accepted / baseline_sweep_s
    speedup = accepted / baseline_tokens
    print(f"{name:16s} tokens/sweep={accepted:.2f} tok/s={tok_s:.2f} speedup={speedup:.2f}x")

assert round(mtp_rows[-1][1] / baseline_sweep_s, 2) == 4.06
assert round(mtp_rows[-1][1] / baseline_tokens, 2) == 5.08

prefetch_rows = [("No prefetch", 633.96, 1.24, 0.00), ("Semantic prefetch", 632.81, 0.42, 0.75), ("Gate-driven", 631.82, 0.17, 0.88), ("Oracle", 631.40, 0.00, 1.00)]
for name, latency_ms, overhead_pct, hit_rate in prefetch_rows:
    print(f"{name:18s} latency={latency_ms:6.2f} ms overhead={overhead_pct:4.2f}% hit={hit_rate:.2f}")

assert isclose(prefetch_rows[0][1] - prefetch_rows[2][1], 2.14, abs_tol=1e-9)
assert isclose(prefetch_rows[0][2] - prefetch_rows[2][2], 1.07, abs_tol=1e-9)

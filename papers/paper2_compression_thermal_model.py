"""Recompute the illustrative compression and thermal table in paper 2."""

from math import isclose

FP16_MB = 256.00
SPARSE_MB = 144.00
LUT_MB = 32.02
ANS_MB = 25.61

rows = [
    ("Baseline FP16", FP16_MB, 1.00, 17.86, 1.25),
    ("2:4 Sparse FP16", SPARSE_MB, 1.78, 10.04, 0.70),
    ("2-bit LUT", LUT_MB, 8.00, 2.23, 0.16),
    ("ANS + 2-bit LUT", ANS_MB, 10.00, 1.79, 0.13),
]

for name, payload, ratio, read_ms, decode_ms in rows:
    calculated_ratio = FP16_MB / payload
    total_ms = read_ms + decode_ms
    print(f"{name:18s} payload={payload:6.2f} MB ratio={calculated_ratio:5.2f}x total={total_ms:5.2f} ms")
    assert isclose(calculated_ratio, ratio, rel_tol=0.01)

assert isclose(FP16_MB / ANS_MB, 10.0, rel_tol=0.01)
assert isclose(17.86 + 1.25, 19.11, abs_tol=1e-9)
assert isclose(1.79 + 0.13, 1.92, abs_tol=1e-9)

ambient_c = 35.0
thermal_resistance_c_per_w = 12.0
active_w = 10.0
idle_w = 1.5
duty_cycle = 0.10
steady_c = ambient_c + thermal_resistance_c_per_w * (active_w * duty_cycle + idle_w * (1.0 - duty_cycle))
print(f"steady-state estimate={steady_c:.1f} C")
assert isclose(steady_c, 63.2, abs_tol=1e-9)
half_duty_c = ambient_c + thermal_resistance_c_per_w * (active_w * 0.50 + idle_w * 0.50)
print(f"50%-duty estimate={half_duty_c:.1f} C")
assert isclose(half_duty_c, 104.0, abs_tol=1e-9)

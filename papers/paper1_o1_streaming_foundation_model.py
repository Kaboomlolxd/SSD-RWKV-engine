"""Recompute the deterministic scenario tables for paper 1.

The script intentionally contains only declared scenario inputs.  It does not
pretend to be an NVMe trace or an end-to-end model benchmark.  The resulting
values are used for the paper's sensitivity figure and audit table.
"""

from __future__ import annotations

from math import isclose


LAYER_MB = 256.0
LAYER_BYTES = LAYER_MB * 1_000_000
SEQ_LENGTHS = (512, 2_048, 8_192, 32_768)
HEADS = 32
RANDOM_READ_US = 20.0
SEQUENTIAL_BW_GBPS = (3.93, 5.85, 6.56, 9.82, 10.99)
GPU_FLOPS = 50e12
LAYER_FLOPS_PER_TOKEN = 2e9


def sequential_ms(bandwidth_gbps: float) -> float:
    return LAYER_BYTES / (bandwidth_gbps * 1_000_000_000) * 1_000.0


def critical_batch(bandwidth_gbps: float) -> float:
    return GPU_FLOPS * LAYER_BYTES / (LAYER_FLOPS_PER_TOKEN * bandwidth_gbps * 1_000_000_000)


def main() -> None:
    print("Declared scenario inputs")
    print(f"layer={LAYER_MB:.2f} MB heads={HEADS} random_read={RANDOM_READ_US:.1f} us")
    print(f"gpu={GPU_FLOPS / 1e12:.1f} TFLOP/s layer_flops={LAYER_FLOPS_PER_TOKEN / 1e9:.1f} GFLOP/token")
    for bw in SEQUENTIAL_BW_GBPS:
        print(f"BW={bw:5.2f} GB/s sequential_ms={sequential_ms(bw):6.2f} critical_batch={critical_batch(bw):7.1f}")
    print("Random lookup reads per token")
    for length in SEQ_LENGTHS:
        reads = length * HEADS
        print(f"L={length:5d} reads={reads:8d} latency_ms={reads * RANDOM_READ_US / 1000:8.2f}")
    assert isclose(sequential_ms(5.85), 43.7607, rel_tol=1e-4)
    assert critical_batch(5.85) > 1_000


if __name__ == "__main__":
    main()

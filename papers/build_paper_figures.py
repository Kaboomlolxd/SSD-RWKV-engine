"""Build data-backed figures used by the paper set.

The legacy-paper panels use explicit scenario inputs printed in their
companion scripts. The SSD-RWKV panels read a selected recorded-evidence root.
The withdrawn BlockPack three-seed replication is not regenerated.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent / "_local_paper_studies" / "2026-10-21"
OUT = ROOT / "figures"
RELEASE_OUT = ROOT / "research_2026" / "figures"
OUT.mkdir(exist_ok=True)
RELEASE_OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def read_json(relative: str):
    return json.loads((STUDY / relative).read_text(encoding="utf-8"))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def blockpack_demo() -> None:
    rows = list(csv.DictReader((ROOT / "blockpack_demo_small_results.csv").open()))
    names = [
        "Hash",
        "Engram-Nine",
        "BlockPack",
        "BlockPack + Bloom",
    ]
    x = np.arange(len(rows))
    mean = np.array([float(r["mean_us"]) for r in rows])
    p95 = np.array([float(r["p95_us"]) for r in rows])
    reads = np.array([int(r["read_calls"]) for r in rows])
    bytes_per_query = np.array([int(r["bytes_read"]) / int(r["num_queries"]) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    axes[0].bar(x - 0.18, mean, 0.36, label="Mean", color="#285f8f")
    axes[0].bar(x + 0.18, p95, 0.36, label="P95", color="#d48b37")
    axes[0].set_ylabel("Lookup time (us)")
    axes[0].set_xticks(x, names, rotation=25, ha="right")
    axes[0].set_title("Recorded 1,000-query demonstration")
    axes[0].legend(frameon=False)
    for i, value in enumerate(mean):
        axes[0].text(i - 0.18, value + 0.7, f"{value:.1f}", ha="center", fontsize=6)
    axes[1].bar(x, reads, color="#4e9f6d")
    axes[1].set_ylabel("File reads")
    axes[1].set_xticks(x, names, rotation=25, ha="right")
    axes[1].set_title("Reads issued per 1,000 queries")
    for i, value in enumerate(reads):
        axes[1].text(i, value + 35, f"{value:,}", ha="center", fontsize=6)
    axes[2].bar(x, bytes_per_query, color="#b279a2")
    axes[2].set_ylabel("Bytes per query")
    axes[2].set_xticks(x, names, rotation=25, ha="right")
    axes[2].set_title("Transfer volume")
    for i, value in enumerate(bytes_per_query):
        axes[2].text(i, value + max(bytes_per_query) * 0.03, f"{value:.0f}", ha="center", fontsize=6)
    fig.tight_layout(w_pad=1.4)
    save(fig, OUT / "blockpack_benchmark_demo.pdf")


def blockpack_sensitivity() -> None:
    """Derived overlap view from the historical aggregate benchmark.

    The source CSV records per-variant means, not the individual trace.  The
    plot therefore applies the same max(0, mean-overlap) rule used by the
    benchmark to the recorded means and labels the result as derived.
    """
    rows = list(csv.DictReader((ROOT / "blockpack_demo_small_results.csv").open()))
    names = ["Hash", "Engram-Nine", "BlockPack", "BlockPack + Bloom"]
    means = np.array([float(r["mean_us"]) for r in rows])
    overlap = np.linspace(0, 30, 101)
    effective = np.maximum(0.0, means[:, None] - overlap[None, :])
    read_per_query = np.array([int(r["read_calls"]) / int(r["num_queries"]) for r in rows])
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    for i, name in enumerate(names):
        axes[0].plot(overlap, effective[i], linewidth=1.7, label=name)
    axes[0].set_xlabel("Hidden overlap window (us)")
    axes[0].set_ylabel("Derived exposed mean (us)")
    axes[0].set_title("Overlap sensitivity from recorded means")
    axes[0].legend(frameon=False, fontsize=6)
    axes[1].bar(x, read_per_query, color="#4e9f6d")
    axes[1].set_xticks(x, names, rotation=25, ha="right")
    axes[1].set_ylabel("Read calls per query")
    axes[1].set_title("File reads per logical lookup")
    for i, value in enumerate(read_per_query):
        axes[1].text(i, value + 0.04, f"{value:.2f}", ha="center", fontsize=7)
    fig.tight_layout(w_pad=2.0)
    save(fig, OUT / "blockpack_overlap_sensitivity.pdf")


def blockpack_replication() -> None:
    """Plot the three-seed local-filesystem replication.

    Each colored line is one query seed.  Black diamonds and whiskers show
    the mean and min-to-max range across the three seeds.  The plot is kept
    deliberately small and explicit because this replication is a host-file
    benchmark, not a device-level NVMe experiment.
    """
    rows = list(csv.DictReader((ROOT / "blockpack_replication_results.csv").open()))
    order = [
        "engram_hash",
        "engram_nine",
        "engram_nine_blockpack",
        "engram_nine_blockpack_bloom",
    ]
    labels = ["Hashed", "Engram-Nine", "BlockPack", "BlockPack\n+Bloom"]
    names = dict(zip(order, labels))
    seeds = sorted({int(row["seed"]) for row in rows})
    x = np.arange(len(order))
    metrics = [
        ("mean_us", "Mean latency (us)", "Local 5,000-query runs"),
        ("read_calls", "Read calls / query", "Physical work"),
        ("bytes_read", "Bytes / query", "Transfer volume"),
    ]
    seed_colors = ["#4c78a8", "#f58518", "#54a24b"]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9))
    for ax, (field, ylabel, title) in zip(axes, metrics):
        values_by_seed = []
        for seed, color in zip(seeds, seed_colors):
            by_variant = {row["variant"]: float(row[field]) for row in rows if int(row["seed"]) == seed}
            values = np.array([by_variant[name] / 5000.0 if field in {"read_calls", "bytes_read"} else by_variant[name] for name in order])
            values_by_seed.append(values)
            ax.plot(x, values, marker="o", linewidth=1.0, markersize=3.5, color=color, alpha=0.78, label=f"seed {seed}")
        matrix = np.vstack(values_by_seed)
        mean = matrix.mean(axis=0)
        low = matrix.min(axis=0)
        high = matrix.max(axis=0)
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="D", color="#222222", markersize=3.2, capsize=3, linewidth=0.9, label="mean / range")
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linewidth=0.35, alpha=0.35)
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.suptitle("Withdrawn: Windows binary reads truncated the payload", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    save(fig, OUT / "blockpack_replication.pdf")


def streaming_model() -> None:
    configs = ["Gen4 TLC", "Gen5 TLC", "Azure Lasv4-like"]
    qd1 = [5.85, 9.82, 3.93]
    qd4 = [6.56, 10.99, 4.41]
    x = np.arange(len(configs))
    fig, ax = plt.subplots(figsize=(6.8, 2.85))
    ax.bar(x - 0.19, qd1, 0.38, label="QD 1", color="#4c78a8")
    ax.bar(x + 0.19, qd4, 0.38, label="QD 4", color="#f58518")
    ax.set_ylabel("Effective sequential bandwidth (GB/s)")
    ax.set_xticks(x, configs)
    ax.set_title("Storage scenario: queue-depth sensitivity")
    ax.legend(frameon=False, ncol=2)
    for i, value in enumerate(qd4):
        ax.text(i + 0.19, value + 0.18, f"{value:.2f}", ha="center", fontsize=7)
    fig.tight_layout()
    save(fig, OUT / "paper1_streaming_bandwidth.pdf")


def streaming_sensitivity() -> None:
    """Show the two scaling laws used in paper 1.

    The left panel is a declared 256 MB layer scenario; the right panel is a
    normalized random-read count.  Both are analytical calculations, not
    device measurements.
    """
    bandwidth = np.linspace(2.5, 12.0, 100)
    layer_bytes = 256.0 * 1_000_000
    sequential_ms = layer_bytes / (bandwidth * 1_000_000_000) * 1000.0
    gpu_flops = 50e12
    layer_flops = 2e9
    critical_batch = gpu_flops * layer_bytes / (layer_flops * bandwidth * 1_000_000_000)
    lengths = np.array([512, 2048, 8192, 32768])
    heads = 32
    random_reads = lengths * heads
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    axes[0].plot(bandwidth, sequential_ms, color="#4c78a8", linewidth=2, label="256 MB layer time")
    axes[0].set_xlabel("Effective sequential bandwidth (GB/s)")
    axes[0].set_ylabel("Layer read time (ms)")
    axes[0].set_title("Streaming path: inverse bandwidth")
    ax0b = axes[0].twinx()
    ax0b.plot(bandwidth, critical_batch, color="#f58518", linewidth=1.8, linestyle="--", label="critical batch")
    ax0b.set_ylabel("Critical batch (scenario)")
    axes[0].axvline(5.85, color="#777", linewidth=0.8)
    axes[0].text(5.95, 45, "Gen4 QD1", fontsize=7)
    axes[1].plot(lengths, random_reads, marker="o", color="#e45756", linewidth=2)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log", base=2)
    axes[1].set_xlabel("Context length (tokens)")
    axes[1].set_ylabel("Independent reads per layer (32 heads)")
    axes[1].set_title("Worst-locality scenario")
    for x, y in zip(lengths, random_reads):
        axes[1].annotate(f"{y:,}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    fig.tight_layout(w_pad=2.2)
    save(fig, OUT / "paper1_streaming_sensitivity.pdf")


def compression_model() -> None:
    labels = ["FP16", "2:4 sparse", "2-bit LUT", "ANS + LUT"]
    payload = np.array([256.00, 144.00, 32.02, 25.61])
    total_ms = np.array([19.11, 10.74, 2.39, 1.92])
    duty = np.linspace(0, 1, 101)
    temperature = 35.0 + 12.0 * (10.0 * duty + 1.5 * (1.0 - duty))
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    axes[0].bar(x, payload, color="#4c78a8")
    axes[0].set_ylabel("Payload (MB)")
    axes[0].set_xticks(x, labels, rotation=28, ha="right")
    axes[0].set_title("Bytes")
    axes[1].bar(x, total_ms, color="#f58518")
    axes[1].set_ylabel("Read + decode (ms)")
    axes[1].set_xticks(x, labels, rotation=28, ha="right")
    axes[1].set_title("Service time")
    axes[2].plot(duty * 100, temperature, color="#54a24b", linewidth=2)
    axes[2].scatter([10], [63.2], color="#b279a2", zorder=3)
    axes[2].set_xlabel("Active duty cycle (%)")
    axes[2].set_ylabel("Steady-state temperature (C)")
    axes[2].set_title("RC thermal model")
    axes[2].set_ylim(45, 140)
    axes[2].annotate("10% -> 63.2 C", (10, 63.2), xytext=(25, 72), arrowprops={"arrowstyle": "->"}, fontsize=7)
    fig.tight_layout(w_pad=1.8)
    save(fig, OUT / "paper2_compression_thermal.pdf")


def compression_sensitivity() -> None:
    """Sensitivity of the compression and thermal model to explicit inputs."""
    ans_ratio = np.linspace(1.0, 1.5, 101)
    payload = 32.02 / ans_ratio
    service = 2.23 / ans_ratio + 0.16 / ans_ratio
    duty = np.linspace(0, 1, 101)
    temperature = 35.0 + 12.0 * (10.0 * duty + 1.5 * (1.0 - duty))
    decode_extra = np.linspace(0, 1.0, 101)
    service_extra = 1.79 + 0.13 + decode_extra
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    axes[0].plot(ans_ratio, payload, color="#4c78a8", linewidth=2)
    axes[0].axvline(1.25, color="#777", linewidth=0.8)
    axes[0].scatter([1.25], [25.616], color="#b279a2", zorder=3)
    axes[0].set_xlabel("ANS ratio after LUT")
    axes[0].set_ylabel("Payload (MB)")
    axes[0].set_title("Entropy ratio sensitivity")
    axes[1].plot(decode_extra, service_extra, color="#f58518", linewidth=2)
    axes[1].axvline(0.0, color="#777", linewidth=0.8)
    axes[1].set_xlabel("Extra decode time (ms)")
    axes[1].set_ylabel("Compressed service (ms)")
    axes[1].set_title("Decode overhead")
    axes[2].plot(duty * 100, temperature, color="#54a24b", linewidth=2)
    axes[2].axvline(10, color="#777", linewidth=0.8)
    axes[2].scatter([10], [63.2], color="#b279a2", zorder=3)
    axes[2].set_xlabel("Active duty cycle (%)")
    axes[2].set_ylabel("Steady temperature (C)")
    axes[2].set_title("RC sensitivity")
    fig.tight_layout(w_pad=1.8)
    save(fig, OUT / "paper2_compression_sensitivity.pdf")


def scheduler_model() -> None:
    methods = ["Baseline", "StateRoll 2", "StateRoll 6", "Tree 4", "Tree 6"]
    accepted = np.array([1.00, 2.29, 2.07, 4.51, 5.08])
    latency = np.array([633.96, 632.81, 631.82, 631.40])
    hit = np.array([0.00, 0.75, 0.88, 1.00])
    pref = ["None", "Semantic", "Gate", "Oracle"]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    axes[0].bar(x, accepted / 1.25, color="#4c78a8")
    axes[0].set_ylabel("Throughput (tokens/s)")
    axes[0].set_xticks(x, methods, rotation=25, ha="right")
    axes[0].set_title("Accepted tokens per 1.25 s sweep")
    for i, value in enumerate(accepted / 1.25):
        axes[0].text(i, value + 0.08, f"{value:.2f}", ha="center", fontsize=6)
    axes[1].plot(pref, latency, marker="o", color="#f58518", label="Latency (ms)")
    axes[1].set_ylabel("Average latency (ms)")
    axes[1].set_title("Prefetch model")
    axes[1].tick_params(axis="x", rotation=25)
    ax2 = axes[1].twinx()
    ax2.plot(pref, hit, marker="s", color="#54a24b", label="Hit rate")
    ax2.set_ylabel("Hit rate")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout(w_pad=2.2)
    save(fig, OUT / "paper3_scheduler_prefetch.pdf")


def scheduler_sensitivity() -> None:
    """Show how sweep time and accepted tokens set throughput."""
    sweep = np.linspace(0.75, 1.75, 101)
    accepted = np.array([1.0, 2.29, 2.07, 4.51, 5.08])
    throughputs = accepted[:, None] / sweep[None, :]
    hit = np.linspace(0, 1, 101)
    no_prefetch = 633.96
    oracle = 631.40
    latency = no_prefetch - (no_prefetch - oracle) * hit
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    labels = ["1", "SR2", "SR6", "Tree4", "Tree6"]
    for i, label in enumerate(labels):
        axes[0].plot(sweep, throughputs[i], linewidth=1.6, label=label)
    axes[0].set_xlabel("Sweep time (s)")
    axes[0].set_ylabel("Throughput (tokens/s)")
    axes[0].set_title("MTP sensitivity to sweep time")
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    axes[1].plot(hit, latency, color="#f58518", linewidth=2)
    axes[1].axvline(0.88, color="#777", linewidth=0.8)
    axes[1].scatter([0.88], [631.82], color="#b279a2", zorder=3)
    axes[1].set_xlabel("Prefetch hit rate")
    axes[1].set_ylabel("Modeled latency (ms)")
    axes[1].set_title("Submission hiding bound")
    fig.tight_layout(w_pad=2.0)
    save(fig, OUT / "paper3_scheduler_sensitivity.pdf")


def resilience_model() -> None:
    update_methods = ["Namespace rewrite", "Append-only log"]
    physical = np.array([4000, 720])
    logical_bw = np.array([0.71, 2.00])
    recovery = np.array([[927, 1218], [5300, 6984]])
    models = ["70B class", "405B class"]
    failures = ["1 failure", "2 failures"]
    x = np.arange(2)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    axes[0].bar(x - 0.18, physical, 0.36, color="#4c78a8", label="Physical writes (MB)")
    ax0b = axes[0].twinx()
    ax0b.bar(x + 0.18, logical_bw, 0.36, color="#54a24b", label="Logical BW (GB/s)")
    axes[0].set_xticks(x, update_methods, rotation=20, ha="right")
    axes[0].set_ylabel("Physical writes (MB)")
    ax0b.set_ylabel("Logical bandwidth (GB/s)")
    axes[0].set_title("Update path")
    axes[1].bar(x - 0.18, recovery[:, 0], 0.36, label=failures[0], color="#f58518")
    axes[1].bar(x + 0.18, recovery[:, 1], 0.36, label=failures[1], color="#b279a2")
    axes[1].set_xticks(x, models)
    axes[1].set_ylabel("Recovery time (ms)")
    axes[1].set_title("Modeled reconstruction")
    axes[1].legend(frameon=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, OUT / "paper4_resilience.pdf")


def resilience_sensitivity() -> None:
    """Parameter sweeps for compaction writes and coded recovery."""
    updates = np.linspace(0, 1, 101)
    # At zero, all updates are appended; at one, a full namespace rewrite is
    # paid for each batch.  The endpoints are the two declared scenarios.
    physical = 720.0 + updates * (4000.0 - 720.0)
    recovery_scale = np.linspace(0.5, 2.0, 101)
    single_70 = 927.0 * recovery_scale
    double_70 = 1218.0 * recovery_scale
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    axes[0].plot(updates * 100, physical, color="#4c78a8", linewidth=2)
    axes[0].axvline(0, color="#54a24b", linewidth=1.2)
    axes[0].axvline(100, color="#e45756", linewidth=1.2)
    axes[0].set_xlabel("Rewrite fraction of update batch (%)")
    axes[0].set_ylabel("Physical writes (MB)")
    axes[0].set_title("Update-path sensitivity")
    axes[1].plot(recovery_scale, single_70, color="#f58518", linewidth=2, label="1 failure")
    axes[1].plot(recovery_scale, double_70, color="#b279a2", linewidth=2, label="2 failures")
    axes[1].axvline(1.0, color="#777", linewidth=0.8)
    axes[1].set_xlabel("Recovery workload scale")
    axes[1].set_ylabel("70B-class recovery (ms)")
    axes[1].set_title("Recovery-budget sensitivity")
    axes[1].legend(frameon=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, OUT / "paper4_resilience_sensitivity.pdf")


def precision_contrast_figure() -> None:
    endpoint = read_json("round2/evidence/summary.json")["corpus_contrasts"]
    midpoint = read_json("round3/evidence/replication_summary.json")["paired_contrasts"]

    def find(rows, candidate, reference):
        return next(row for row in rows
                    if row["candidate"] == candidate and row["reference"] == reference)

    pairs = [
        ("Dense norm vs all U8", "controls_u8_g128_dense_norm", "controls_u8_g128"),
        ("G32 vs G128 after norm", "controls_u8_g32_dense_norm", "controls_u8_g128_dense_norm"),
    ]
    means = np.array([[find(endpoint, a, b)["mean_delta_nats"], find(midpoint, a, b)["mean_delta_nats"]] for _, a, b in pairs])
    low = np.array([[find(endpoint, a, b)["bootstrap95"][0], find(midpoint, a, b)["bootstrap95"][0]] for _, a, b in pairs])
    high = np.array([[find(endpoint, a, b)["bootstrap95"][1], find(midpoint, a, b)["bootstrap95"][1]] for _, a, b in pairs])
    y = np.arange(len(pairs))
    fig, ax = plt.subplots(figsize=(6.8, 2.45))
    for i, color, label in [(0, "#4c78a8", "Endpoint"), (1, "#f58518", "Midpoint")]:
        ax.errorbar(means[:, i], y + (i - 0.5) * 0.18, xerr=[means[:, i] - low[:, i], high[:, i] - means[:, i]], fmt="o", color=color, capsize=3, label=label)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(y, [p[0] for p in pairs])
    ax.set_xlabel("Paired change in mean loss (nats per target)")
    ax.set_title("Recorded paired contrasts across selected windows")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    save(fig, RELEASE_OUT / "precision_contrasts.pdf")


def supporting_evidence_figure() -> None:
    summary = read_json("round2/evidence/summary.json")
    batch = read_json("round2/evidence/same_api_batch.json")["rows"]
    reuse = read_json("round2/evidence/reuse_crossover.json")["rows"]
    restore = summary["state_restore_mixture"]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2))

    # Batch sharing speedup.
    bx = np.array([row["batch_size"] for row in batch])
    bs = np.array([row["singleton_median_seconds"] / row["shared_median_seconds"] for row in batch])
    axes[0, 0].plot(bx, bs, marker="o", color="#4c78a8")
    axes[0, 0].axhline(1, color="#777", linewidth=0.8)
    axes[0, 0].set_xlabel("Sessions")
    axes[0, 0].set_ylabel("Singleton/shared time")
    axes[0, 0].set_title("Shared layer sweep")

    # Restore depth.
    rx = np.array([row["checkpoint_interval"] for row in restore])
    rm = np.array([row["median_ms"] for row in restore])
    rp = np.array([row["p95_ms"] for row in restore])
    axes[0, 1].plot(rx, rm, marker="o", label="Median", color="#54a24b")
    axes[0, 1].plot(rx, rp, marker="s", label="P95", color="#e45756")
    axes[0, 1].set_xlabel("Checkpoint interval")
    axes[0, 1].set_ylabel("Restore time (ms)")
    axes[0, 1].set_title("Exact state restoration")
    axes[0, 1].legend(frameon=False)

    # Compare one packed GEMV with a decode-once, one-use dense path.
    labels = [f"{r['name'].split('.')[1]}\n{r['codec']}" for r in reuse]
    ratio = np.array([r["component_timings"]["packed_gemv"]["median_ms"] / (r["component_timings"]["decode"]["median_ms"] + r["component_timings"]["resident_gemv"]["median_ms"]) for r in reuse])
    axes[1, 0].bar(np.arange(len(labels)), ratio, color="#f58518")
    axes[1, 0].axhline(1, color="#777", linewidth=0.8)
    axes[1, 0].set_ylabel("Packed / (decode + dense GEMV)")
    axes[1, 0].set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    axes[1, 0].set_title("Decode reuse cost at one use")

    # Promotion policy outcome.
    prom = summary["promotion"]
    lut = next(row for row in prom if row["codec"] == "lut2")
    u8 = next(row for row in prom if row["codec"] == "u8")
    categories = ["Wins", "Ties", "Losses"]
    axes[1, 1].bar(np.arange(3) - 0.18, [lut["ratio_wins"], lut["ratio_ties"], lut["ratio_losses"]], 0.36, label="LUT2", color="#b279a2")
    axes[1, 1].bar(np.arange(3) + 0.18, [u8["ratio_wins"], u8["ratio_ties"], u8["ratio_losses"]], 0.36, label="U8", color="#4c78a8")
    axes[1, 1].set_xticks(np.arange(3), categories)
    axes[1, 1].set_ylabel("Comparisons (n=24 each)")
    axes[1, 1].set_title("Benefit-per-byte vs highest-stall")
    axes[1, 1].legend(frameon=False)

    fig.suptitle("Supporting evidence from the recorded SSD-RWKV studies", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, RELEASE_OUT / "supporting_evidence.pdf")


def precision_followup_figure() -> None:
    summary_path = ROOT / "research_2026" / "evidence" / "2026-10-30" / "summary.json"
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    colors = {"small": "#286f9c", "large": "#d17a22"}
    labels = {"small": "0.1B, 12 windows", "large": "2.9B, 6 windows"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for i, size in enumerate(["small", "large"]):
        contrasts = summary["quality"].get(size, {}).get("contrasts", [])
        by_name = {(c["candidate"], c["reference"]): c for c in contrasts}
        for ax, ref, y in [(axes[0], "all_u8_g128", i), (axes[1], "native", i)]:
            row = by_name.get(("u8_g128_dense_norm", ref))
            if row is None:
                continue
            lo, hi = row["bootstrap95"]
            ax.errorbar(row["mean_delta"], y,
                xerr=[[row["mean_delta"] - lo], [hi - row["mean_delta"]]],
                fmt="o", capsize=4, color=colors[size], markersize=4)
    for ax, title, xlabel in [
        (axes[0], "Preserving normalization vs all-U8 controls", "Paired loss change (nats/target)"),
        (axes[1], "Preserving normalization vs dense reference", "Candidate loss change (nats/target)"),
    ]:
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_yticks([0, 1], [labels["small"], labels["large"]])
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[1].invert_yaxis()
    fig.tight_layout(w_pad=2.0)
    save(fig, RELEASE_OUT / "precision_followup.pdf")


def main() -> None:
    global STUDY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=STUDY,
                        help="Recorded evidence root, including round2/ and round3/")
    args = parser.parse_args()
    STUDY = args.evidence_root.resolve()
    if not (STUDY / "round2/evidence/summary.json").is_file():
        parser.error(f"recorded evidence not found under {STUDY}")
    blockpack_demo()
    blockpack_sensitivity()
    streaming_model()
    streaming_sensitivity()
    compression_model()
    compression_sensitivity()
    scheduler_model()
    scheduler_sensitivity()
    resilience_model()
    resilience_sensitivity()
    precision_contrast_figure()
    supporting_evidence_figure()
    precision_followup_figure()
    print("Wrote figures to", OUT, "and", RELEASE_OUT)


if __name__ == "__main__":
    main()

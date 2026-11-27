"""Plot the combined manuscript's later studies from saved analysis records.

Requires Matplotlib and NumPy. This script does not run inference or resample
evidence. Three earlier figure PDFs are retained; the paired-contrast figure
is rebuilt with both candidate and reference identities checked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
PROVENANCE = ROOT / "evidence/2026-11-15-visuals/figure_provenance.json"
INPUTS: dict[str, str] = {}
PLOTS: dict[str, dict] = {}
BLUE = "#2b6c8e"
ORANGE = "#ad641e"
GREEN = "#39775f"
GRAY = "#656565"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(relative: str):
    path = ROOT / relative
    INPUTS[relative] = sha256(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, filename: str, data: dict) -> None:
    path = OUT / filename
    fig.savefig(path, bbox_inches="tight", pad_inches=0.05,
                metadata={"Creator": "SSD-RWKV manuscript figure builder",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)
    PLOTS[filename] = {"sha256": sha256(path), "data": data}


def component_figure() -> None:
    analysis = read("evidence/2026-11-12/normalization_analysis.json")
    order = [
        ("all_u8_g128", "All U8"),
        ("u8_dense_norm", "Preserve all norm."),
        ("u8_dense_norm_weights", "Preserve scales"),
        ("u8_dense_norm_biases", "Preserve biases"),
        ("u8_dense_att_norm", "Preserve att. norm."),
        ("u8_dense_block_norm", "Preserve block norm."),
    ]
    policies = {row["policy"]: row for row in analysis["policies"]}
    contrasts = {row["candidate"]: row for row in analysis["contrasts"]
                 if row["reference"] == "native"}
    uniform_bytes = policies["all_u8_g128"]["control_bytes"]
    fig, (loss_ax, byte_ax) = plt.subplots(
        1, 2, figsize=(7.0, 2.85), sharey=True,
        gridspec_kw={"width_ratios": [2.25, 1], "wspace": 0.13})
    data = []
    for y, (name, label) in enumerate(order):
        row = contrasts[name]
        lo, hi = row["window_bootstrap95"]
        mean = row["mean_delta"]
        extra = policies[name]["control_bytes"] - uniform_bytes
        color = ORANGE if name in {"u8_dense_norm_weights", "u8_dense_norm_biases"} else BLUE
        loss_ax.scatter(row["window_deltas"], y + np.linspace(-0.13, 0.13, 6),
                        s=12, color="#aaa9a6", alpha=0.8, zorder=2)
        loss_ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="D",
                         markersize=4, capsize=3, color=color, zorder=3)
        byte_ax.barh(y, extra / 1000, height=0.42, color=color, alpha=0.8)
        byte_ax.text(extra / 1000 + 4, y, f"{extra/1000:.1f}", va="center", fontsize=8)
        data.append({"policy": name, "label": label, "mean_delta_nll": mean,
                     "window_bootstrap95": [lo, hi], "window_deltas": row["window_deltas"],
                     "encoded_control_bytes": policies[name]["control_bytes"],
                     "extra_control_bytes_vs_all_u8": extra})
    loss_ax.axvline(0, color="#6b6b6b", linewidth=0.7)
    loss_ax.set_yticks(np.arange(len(order)), [label for _, label in order])
    loss_ax.invert_yaxis()
    loss_ax.set_xlim(-0.025, 0.51)
    loss_ax.set_xlabel("Loss increase (nats per target)")
    loss_ax.set_title("a  Prediction loss", loc="left")
    loss_ax.grid(axis="x", alpha=0.18)
    byte_ax.set_xlim(0, 205)
    byte_ax.set_xticks([0, 100, 200])
    byte_ax.set_xlabel("Extra control bytes (kB)")
    byte_ax.set_title("b  Byte cost", loc="left")
    byte_ax.tick_params(axis="y", length=0)
    byte_ax.grid(axis="x", alpha=0.18)
    fig.subplots_adjust(left=0.235, right=0.98, top=0.88, bottom=0.19)
    save(fig, "normalization_components.pdf", {
        "windows": analysis["windows"], "targets_per_policy": analysis["targets_per_policy"],
        "byte_unit": "decimal kB", "rows": data})


def deployment_figure() -> None:
    analysis = read("evidence/2026-11-12-practical/analysis.json")
    pread = read("evidence/2026-11-12-practical-pread-timing/analysis.json")
    claims = read("evidence/2026-11-12-practical/practical_claims.json")
    configs = [
        ("fp16_resident", "FP16", GRAY),
        ("g32_streaming", "U8 g32, mmap", BLUE),
        ("q4k_resident", "Q4_K", ORANGE),
        ("pread", "U8 g32, pread", GREEN),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.12], "wspace": 0.21})
    data = []
    for y, (name, label, color) in enumerate(configs):
        timing = pread["timing"] if name == "pread" else analysis["timing"][name]
        payload = claims["active_weight_payload_bytes"]["g32_streaming" if name == "pread" else name]
        peak = timing["peak_process_rss_bytes"]["median"]
        row = {"configuration": name, "label": label, "active_payload_bytes": payload,
               "median_peak_working_set_bytes": peak,
               "repeat_request_seconds": timing["warm_wall_seconds"]}
        if name != "pread":
            quality = analysis["quality"][name]
            mean, (lo, hi) = quality["delta_nll"], quality["ordinary_bootstrap_95"]
            axes[0].errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt="D",
                             markersize=4, capsize=3, color=color)
            row["quality"] = {"targets": quality["targets"], "delta_nll": mean,
                              "window_bootstrap95": [lo, hi]}
        else:
            axes[0].text(0.105, y, "64-target\ndiagnostic only", ha="center", va="center",
                         fontsize=7.5, color=GRAY)
        axes[1].scatter(payload/1e9, y-0.08, marker="o", s=26,
                        facecolors="white", edgecolors=color, linewidths=1.2, zorder=3)
        axes[1].scatter(peak/1e9, y+0.08, marker="D", s=20, color=color, zorder=3)
        times = timing["warm_wall_seconds"]
        axes[2].scatter(times["values"], y + np.linspace(-0.12, 0.12, 3),
                        color=color, alpha=0.65, s=14)
        axes[2].scatter(times["median"], y, marker="D", color=color, s=28, zorder=4)
        axes[2].text(times["max"]*1.12, y, f"{times['median']:.2f}", va="center", fontsize=7.5)
        data.append(row)
    axes[0].set_yticks(range(4), [label for _, label, _ in configs])
    axes[0].invert_yaxis()
    axes[0].set_ylim(3.55, -0.55)
    axes[0].axvline(0, color="#777", linewidth=0.7)
    axes[0].set_xlim(-0.02, 0.23)
    axes[0].set_xticks([0, 0.1, 0.2])
    axes[0].set_title("a  Prediction loss", loc="left")
    axes[0].set_xlabel("Extra loss (nats/target)")
    axes[1].set_xlim(0, 7.25)
    axes[1].set_xticks([0, 2, 4, 6])
    axes[1].set_title("b  Payload and memory", loc="left")
    axes[1].set_xlabel("Decimal GB")
    axes[1].legend(handles=[
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=GRAY,
               color="none", label="Payload", markersize=4),
        Line2D([], [], marker="D", color="none", markerfacecolor=GRAY,
               markeredgecolor=GRAY, label="Working set", markersize=4),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.31), frameon=False,
       ncol=2, columnspacing=0.6, handletextpad=0.3, fontsize=7)
    axes[2].set_xscale("log")
    axes[2].set_xlim(3, 150)
    axes[2].set_xticks([4, 10, 30, 100])
    axes[2].xaxis.set_major_formatter(ScalarFormatter())
    axes[2].set_title("c  Repeated request", loc="left")
    axes[2].set_xlabel("Seconds (log scale)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.18)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.87, bottom=0.26)
    save(fig, "deployment_tradeoffs.pdf", {"rows": data,
        "scope": "Warm-file CPU execution. Pread timing cohort is separate; pread has no complete 384-target quality evaluation."})


def shared_figure() -> None:
    systems = read("evidence/2026-10-30/systems.json")
    claims = read("evidence/2026-11-12-practical/practical_claims.json")
    medians = {row["sessions"]: row for row in claims["shared_workloads"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.3})
    data = []
    for x, row in enumerate(systems["rows"]):
        sessions = row["sessions"]
        values = [trial["singleton_seconds"] / trial["shared_seconds"] for trial in row["trials"]]
        summary = medians[sessions]
        ratio = summary["completion_ratio"]
        axes[0].scatter(x + np.linspace(-0.12, 0.12, len(values)), values,
                        s=19, color=ORANGE, alpha=0.7, zorder=3)
        axes[0].scatter(x, ratio, marker="D", s=32, color=BLUE, zorder=4)
        axes[0].text(x, max(values) + 0.18, f"{ratio:.2f}", ha="center", fontsize=8)
        axes[1].bar(x-0.18, summary["logical_provider_bytes_singleton"]/1e9,
                    width=0.34, color=BLUE, label="Sequential" if x == 0 else None)
        axes[1].bar(x+0.18, summary["logical_provider_bytes_shared"]/1e9,
                    width=0.34, color=ORANGE, label="Shared" if x == 0 else None)
        data.append({"sessions": sessions, "paired_trial_ratios": values,
                     "ratio_of_median_times": ratio,
                     "logical_provider_bytes_singleton": summary["logical_provider_bytes_singleton"],
                     "logical_provider_bytes_shared": summary["logical_provider_bytes_shared"]})
    for ax in axes:
        ax.set_xticks([0, 1, 2], [1, 2, 4])
        ax.set_xlabel("Sessions")
    axes[0].set_xlim(-0.4, 2.4)
    axes[0].set_ylim(0, 4.2)
    axes[0].axhline(1, color="#777", linewidth=0.8)
    axes[0].set_ylabel("Sequential/shared completion time")
    axes[0].set_title("a  Completion ratio", loc="left")
    axes[0].grid(axis="y", alpha=0.18)
    axes[0].legend(handles=[
        Line2D([], [], color="none", marker="o", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, label="Paired trial", markersize=4),
        Line2D([], [], color="none", marker="D", markerfacecolor=BLUE,
               markeredgecolor=BLUE, label="Ratio of medians", markersize=4),
    ], loc="upper left", frameon=False, fontsize=7)
    axes[1].set_ylim(0, 13)
    axes[1].set_ylabel("Logical provider bytes (GB)")
    axes[1].set_title("b  Provider work", loc="left")
    axes[1].legend(loc="upper left", frameon=False)
    axes[1].grid(axis="y", alpha=0.18)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.87, bottom=0.19)
    save(fig, "shared_execution.pdf", {"output_tokens_per_session": systems["tokens_per_session"],
         "rows": data, "scope": systems["scope"]})


def pilot_contrast_figure() -> None:
    endpoint = read("evidence/2026-11-15-visuals/historical/endpoint_summary.json")["corpus_contrasts"]
    midpoint = read("evidence/2026-11-15-visuals/historical/midpoint_summary.json")["paired_contrasts"]
    pairs = [
        ("Preserve norm. vs all U8", "controls_u8_g128_dense_norm", "controls_u8_g128"),
        ("Group 32 vs 128 after norm.", "controls_u8_g32_dense_norm", "controls_u8_g128_dense_norm"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    data = []
    for y, (label, candidate, reference) in enumerate(pairs):
        for rows, shift, color, pilot in [(endpoint, -0.1, BLUE, "Endpoint"),
                                           (midpoint, 0.1, ORANGE, "Midpoint")]:
            row = next(row for row in rows if row["candidate"] == candidate
                       and row["reference"] == reference)
            mean = row["mean_delta_nats"]
            lo, hi = row["bootstrap95"]
            ax.errorbar(mean, y+shift, xerr=[[mean-lo], [hi-mean]],
                         fmt="o", color=color, markersize=4, capsize=3,
                         label=pilot if y == 0 else None)
            data.append({"pilot": pilot, "candidate": candidate, "reference": reference,
                         "mean_delta_nats": mean, "bootstrap95": [lo, hi]})
    ax.axvline(0, color="#777", linewidth=0.8)
    ax.set_yticks([0, 1], [row[0] for row in pairs])
    ax.set_ylim(1.45, -0.45)
    ax.set_xlim(-0.31, 0.025)
    ax.set_xlabel("Paired loss change (nats per target)")
    ax.legend(loc="lower left", frameon=False, ncol=2)
    ax.grid(axis="x", alpha=0.18)
    fig.subplots_adjust(left=0.34, right=0.98, top=0.96, bottom=0.27)
    save(fig, "precision_contrasts.pdf", {
        "rows": data,
        "correction": "The earlier endpoint plot selected the first candidate match, whose reference was all-U8. The group-refinement row now selects controls_u8_g128_dense_norm as its reference, matching the row label and manuscript text."})


def main() -> None:
    OUT.mkdir(exist_ok=True)
    component_figure()
    deployment_figure()
    shared_figure()
    pilot_contrast_figure()
    record = {
        "purpose": "Figures for the restored-visuals manuscript revision. Existing recorded measurements only; no new inference or bootstrap resampling.",
        "script_sha256": sha256(Path(__file__)),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "source_sha256": INPUTS,
        "figures": PLOTS,
        "retained_figure_sha256": {name: sha256(OUT/name) for name in [
            "control_precision.pdf", "precision_followup.pdf", "supporting_evidence.pdf"]},
    }
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Generated " + ", ".join(PLOTS))


if __name__ == "__main__":
    main()

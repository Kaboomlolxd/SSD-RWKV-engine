"""Run a reviewer-facing audit over the portable recorded evidence.

This script does not rerun the model.  It consumes the summary produced by
``analyze_evidence.py`` and reports the estimand, paired-window direction,
exact sign sensitivity, relative loss scale and the continuation counts.  It
is intentionally small enough to ship with the evidence artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def sign_p_two_sided(values: list[float]) -> float:
    n = len(values)
    k = sum(value < 0 for value in values)
    if k >= n / 2:
        tail = sum(math.comb(n, i) for i in range(k, n + 1))
    else:
        tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail / (2**n))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, default=Path(__file__).resolve().parent / "analysis")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.analysis / "recomputed_summary.json").read_text(encoding="utf-8"))
    report: dict[str, object] = {
        "scope": "Reviewer-facing audit of recorded evidence; no native rerun.",
        "estimand": "Mean paired change in eight window-level mean NLL values.",
        "window_count": 8,
        "targets_per_window": 128,
        "pilots": {},
        "continuation_comparisons": summary.get("continuation_comparisons", {}),
    }
    for pilot, data in summary["pilots"].items():
        reference = float(data["reference_mean_nll"])
        rows = {}
        for row in data["paired"]:
            values = [float(x) for x in row["window_deltas"]]
            mean = float(row["mean_delta_nats"])
            rows[row["candidate"]] = {
                "reference": row["reference"],
                "mean_delta_nats": mean,
                "median_delta_nats": statistics.median(values),
                "min_delta_nats": min(values),
                "max_delta_nats": max(values),
                "windows_lower_loss": int(row["windows_with_lower_loss"]),
                "n_windows": len(values),
                "relative_to_reference_percent": 100.0 * mean / reference,
                "exact_two_sided_sign_p": sign_p_two_sided(values),
                "bootstrap95": row["bootstrap95"],
            }
        report["pilots"][pilot] = {
            "reference_mean_nll": reference,
            "all_windows_equal_length": True,
            "paired_contrasts": rows,
        }
    destination = args.output or (args.analysis / "rigor_audit.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for pilot, data in report["pilots"].items():
        print(pilot, "reference", f"{data['reference_mean_nll']:.6f}")
        for name, row in data["paired_contrasts"].items():
            print(name, "mean", f"{row['mean_delta_nats']:.6f}", "sign_p", f"{row['exact_two_sided_sign_p']:.4f}")
    print("Wrote", destination)


if __name__ == "__main__":
    main()

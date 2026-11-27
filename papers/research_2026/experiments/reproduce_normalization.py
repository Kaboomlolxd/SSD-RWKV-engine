"""Run or reanalyze the frozen November study in a new output directory.

The frozen runner stays byte-identical to the protocol. This wrapper selects
the output directory and records the actual invocation time for later reruns.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "analyze"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recorded-dir", type=Path,
                        default=root / "papers/research_2026/evidence/2026-11-12")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    recorded = args.recorded_dir.resolve()
    if output == recorded or recorded in output.parents:
        raise ValueError("Choose a separate output directory, outside recorded evidence")
    output.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("normalization_study.py")
    spec = importlib.util.spec_from_file_location("frozen_normalization", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = output
    if args.action == "analyze":
        for name in ["normalization_protocol.json", "normalization_components.json"]:
            destination = output / name
            if destination.exists():
                raise FileExistsError("Choose a fresh analysis output directory")
            shutil.copy2(recorded / name, destination)
    invocation = {
        "utc_started": datetime.now(timezone.utc).isoformat(), "action": args.action,
        "frozen_protocol_date": "2026-11-12",
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "recorded_dir": str(recorded) if args.action == "analyze" else None,
    }
    with (output / ("invocation_" + args.action + ".json")).open("x", encoding="utf-8") as stream:
        json.dump(invocation, stream, indent=2)
        stream.write("\n")
    getattr(module, args.action)()


if __name__ == "__main__":
    main()

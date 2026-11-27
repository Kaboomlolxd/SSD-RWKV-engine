"""Report a completed checkpoint under the frozen matched-budget protocol.

Independent of the other checkpoint: never report partial windows or substitute
an available policy. No model, DLL, torch or local reference-logit cache needed.
"""
import argparse
import hashlib
import json
from itertools import product
import math
from pathlib import Path

import numpy as np


def report(folder, size):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    def digest(name):
        return hashlib.sha256((folder / name).read_bytes()).hexdigest()

    def check(ok, msg):
        if not ok:
            raise ValueError(msg)

    protocol, windows = read("protocol.json"), read("windows.json")
    ph = digest("protocol.json")
    check(protocol["windows_sha256"] == digest("windows.json"), "window hash mismatch")
    check(protocol["horizons"] == [32, 256] and protocol["targets"] == 48 and len(windows) == 12, "wrong design")
    sources = list(dict.fromkeys(w["source"] for w in windows))
    groups = [[i for i, w in enumerate(windows) if w["source"] == source] for source in sources]
    check(len(groups) == 4 and all(len(g) == 3 for g in groups), "wrong strata")
    rng = np.random.default_rng(2026112419)
    sampled = np.concatenate([rng.choice(g, (5000, 3), replace=True) for g in groups], axis=1)

    def paired(d):
        return np.r_[d.mean(), np.quantile(d[sampled].mean(axis=1), [.025, .975])]

    mat = {}
    names = ["fp16", "uniform", "control", "norm"]
    records = {name: read(f"{size}_{name}.json") for name in names}
    for pol, r in records.items():
        check((r["checkpoint"], r["policy"], r["protocol_sha256"], len(r["windows"])) ==
              (size, pol, ph, 24), "record identity mismatch")
        if pol != "fp16":
            check(len(r["prefix_replay_max_abs"]) == 3 and all(0 <= v <= .005 for v in r["prefix_replay_max_abs"]), "prefix replay failure")
        for j, h in enumerate((32, 256)):
            rows = []
            for i, w in enumerate(windows):
                row = r["windows"][2*i+j]
                ref = records["fp16"]["windows"][2*i+j]
                check((row["id"], row["source"], row["context"], row["target"]) ==
                      (w["id"], w["source"], h, w["targets"]), "unpaired targets")
                check(row["reference_sha256"] == ref["reference_sha256"] and row["ref_top1"] == ref["top1"], "unpaired reference")
                check(all(len(row[k]) == 48 for k in ("target", "nll", "kl_ref_to_candidate", "top1", "ref_top1")), "incomplete window")
                rows.append([np.mean(row["nll"]), np.mean(row["kl_ref_to_candidate"]),
                             np.mean(np.equal(row["top1"], ref["top1"])), row["state_rel_l2"]])
            arr = np.asarray(rows)
            check(np.isfinite(arr).all(), "non-finite metric")
            mat[pol, h] = arr
    packs = protocol["packs"][size]
    for key in ("record_bytes", "payload_bytes"):
        check(packs["norm"][key] == packs["control"][key], "unmatched bytes")
    effects = {h: mat["norm", h] - mat["control", h] for h in (32, 256)}
    def fmt(d):
        m, lo, hi = paired(d)
        return f"{m:+.6f} [{lo:+.6f}, {hi:+.6f}]"
    label = {"small": "0.1B", "large": "2.9B"}[size]
    lines = [f"# Equal-budget result: {label} RWKV-7", "",
             "All four policies and both context lengths are complete for this checkpoint. "
             "There are 12 paired windows from four fixed files and 576 distinct target positions. "
             "Intervals resample windows within those files. Negative NLL differences favor preserving normalization.",
             "", f"**Primary, context 256: {fmt(effects[256][:, 0])} nats per target** "
             "(normalization minus one fixed width-matched control allocation; conditional 95% interval).",
             "", f"Aligned weight file: {packs['norm']['payload_bytes']:,} bytes for each allocation; "
             f"{packs['norm']['record_bytes']:,} record bytes. JSON metadata is separate.", "",
             "| Norm minus control | 32-token context | 256-token context | Paired difference (256 minus 32) |",
             "| --- | ---: | ---: | ---: |"]
    for k, metric in enumerate(("NLL, nats/target", "KL(FP16 to candidate), nats", "Top-1 agreement, fraction", "Terminal relative L2")):
        a, b = (effects[h][:, k] for h in (32, 256))
        lines.append(f"| {metric} | {fmt(a)} | {fmt(b)} | {fmt(b-a)} |")
    lines += ["", "| Policy | Context | Mean NLL | Mean KL from FP16 | Top-1 agreement | Mean terminal relative L2 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for h in (32, 256):
        for pol in names:
            lines.append(f"| {pol} | {h} | " + " | ".join(f"{z:.6f}" for z in mat[pol, h].mean(axis=0)) + " |")
    lines += ["", "| Source | Window | NLL difference, 32 | NLL difference, 256 |", "| --- | --- | ---: | ---: |"]
    for i, w in enumerate(windows):
        lines.append(f"| {w['source']} | {w['id']} | {effects[32][i,0]:+.6f} | {effects[256][i,0]:+.6f} |")
    # Additional descriptive sensitivity checks; the original protocol's 5,000-draw interval above remains primary.
    d = effects[256][:,0]
    if not all(len(g)==3 for g in groups):
        raise ValueError('Exact sensitivity calculation assumes three windows per file')
    sums = [np.asarray([d[list(ix)].sum() for ix in product(g,repeat=3)]) for g in groups]
    combined = sums[0]
    for values in sums[1:]:
        combined = np.add.outer(combined,values).ravel()
    lo,hi=np.quantile(combined/12,[.025,.975])
    lines += ['', '### Exploratory sensitivity of the primary contrast', '',
              f'{int((d<0).sum())}/12 windows favor normalization. Exhaustively enumerating the {math.prod(len(x) for x in sums):,} equally likely ordered within-source resamples yields a percentile interval of [{lo:+.6f}, {hi:+.6f}]. This checks Monte Carlo sensitivity; it uses the same data, not an independent sample.', '',
              '| Source | Within-source mean | Mean after omitting this source |','| --- | ---: | ---: |']
    for src,ix in zip(sources,groups):
        lines.append(f'| {src} | {d[ix].mean():+.6f} | {np.delete(d,ix).mean():+.6f} |')
    lines += ["", "These are diagnostic comparisons. They do not supply an equivalence margin, "
              "certify the packs, or evaluate predictions on an application task.", "", f"Protocol SHA-256: `{ph}`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("size", choices=["small", "large"])
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = report(args.folder, args.size)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(result)
    else:
        print(result)

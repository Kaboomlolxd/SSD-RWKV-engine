"""Exploratory codec-only reconstruction error on the matched BF16 vector sets.

Reports the error removed on selected source vectors relative to uniform U8.
Does not estimate the effect of perturbations on activations or text scores.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from build_budget_packs import ROOT, WORK, location


def measure(protocol_path, work):
    protocol = json.loads(protocol_path.read_bytes())
    out = {}
    for size, packs in protocol["packs"].items():
        out[size] = {}
        def manifest(policy):
            base = location(work, size, policy)
            raw = (base / "manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != packs[policy]["files"]["manifest.json"]:
                raise ValueError("Changed manifest")
            entries = json.loads(raw)["tensors"]
            return base / "weights.bin", {e["name"]:e for e in entries}

        def payload(f, e):
            f.seek(e["offset"])
            data = f.read(e["length"])
            if len(data) != e["length"]:
                raise ValueError("Truncated record")
            return data

        ufile, ue = manifest("uniform")
        with ufile.open("rb") as uf:
            for pol in ("norm", "control"):
                dfile, de = manifest(pol)
                rows = {}
                with dfile.open("rb") as df:
                    for n in packs[pol]["dense_names"]:
                        a, b = de[n], ue[n]
                        if not (a["dequant"] == "none" and a["dtype"] == "bfloat16" and
                                a["shape"] == b["shape"] and b["dequant"] == "scale_u8_grouped"):
                            raise ValueError(n)
                        org, q = payload(df, a), payload(uf, b)
                        src = (np.frombuffer(org, "<u2").astype("<u4") << 16).view("<f4")
                        count = math.prod(a["shape"])
                        if count != len(src) or count % 32 or q[:8] != b"SG8\x01\x20\0\0\0" or len(q) != 8 + count + 8*(count//32):
                            raise ValueError("Unexpected group extent")
                        limits = np.frombuffer(q, "<f4", count=2*(count//32), offset=8).reshape(-1, 2)
                        codes = np.frombuffer(q, "u1", offset=8+8*(count//32)).reshape(-1,32)
                        # FP32 arithmetic in the engine's standard grouped-U8 decoder.
                        d = (limits[:,1] - limits[:,0])*np.float32(1/255)
                        rec = (limits[:,0,None] + codes.astype("f4")*d[:,None]).ravel()
                        diff = rec.astype("f8") - src.astype("f8")
                        rows[n] = dict(elements=count, sse=float(np.square(diff).sum()),
                                       max_abs=float(np.abs(diff).max()),
                                       bf16_sha256=hashlib.sha256(org).hexdigest(),
                                       g32_sha256=hashlib.sha256(q).hexdigest())
                total = sum(r["elements"] for r in rows.values())
                sse = math.fsum(r["sse"] for r in rows.values())
                out[size][pol] = dict(elements=total, tensors=len(rows), squared_error_removed=sse,
                                      rmse=math.sqrt(sse/total), max_abs=max(r["max_abs"] for r in rows.values()),
                                      by_tensor=rows)
    return dict(protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(), checkpoints=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--protocol", type=Path, default=ROOT/"papers/research_2026/evidence/2026-11-24-matched-budget/protocol.json")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = measure(args.protocol, args.work)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for name, policies in result["checkpoints"].items():
        for pol, v in policies.items():
            print(name, pol, {k:x for k,x in v.items() if k != "by_tensor"})

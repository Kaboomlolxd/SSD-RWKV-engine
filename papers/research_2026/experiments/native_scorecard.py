"""Make an accessible per-checkpoint report from the verified native analysis."""
import argparse
import math
from pathlib import Path
from calibrated_data import orig,OUT


def scorecard(size):
    d=orig.read(OUT/f"{size}_native_analysis.json");w=orig.read(orig.OUT/"windows.json")
    if d["phase"]!="native" or d["protocol_sha256"]!=orig.sha(OUT/"protocol.json") or d["checkpoint"]!=size:
        raise ValueError("wrong analysis")
    for k,h in d["inputs"].items():
        # Parent and follow-up have distinct record names in this audit.
        paths=[p for p in (OUT/k,orig.OUT/k) if p.is_file()]
        if len(paths)!=1 or orig.sha(paths[0])!=h:raise ValueError("input drift: "+k)
    c=d["calibrated_minus_norm"];title={"small":"0.1B","large":"2.9B"}[size]
    lines=[f"# Native predictions: {title}","",
           "Twelve windows, 48 targets each; context 256. The two allocation packs have identical aligned file and record lengths. Loss and KL are nats per target. KL is from the resident FP16 next-token distribution to the candidate.",
           "","| Policy | Observed-token NLL | KL | Top-one matches with FP16 / 576 | Mean terminal relative L2 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for name,q in d["policies"].items():
        lines.append(f"| {name} | {q['nll']:.6f} | {q['kl']:.6f} | {round(576*q['top1'])} | {q['state']:.6f} |")
    lines+=["","| Calibration minus normalization | Mean | Paired conditional 95% interval |",
            "| --- | ---: | ---: |"]
    for metric,name in (("nll","NLL (primary)"),("kl","KL"),("top1","Top-one agreement, fraction"),("state","Terminal state relative L2")):
        q=c[metric];lo,hi=q["conditional95"]
        lines.append(f"| {name} | {q['mean']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines+=["","| Evaluation file | Within-file NLL difference | NLL difference with file omitted |",
            "| --- | ---: | ---: |"]
    for src,mean in c["nll"]["source_means"].items():
        remain=[v for row,v in zip(w,c["nll"]["deltas"]) if row["source"]!=src]
        if len(remain)!=9:raise ValueError("unexpected omissions")
        lines.append(f"| {src} | {mean:+.6f} | {math.fsum(remain)/len(remain):+.6f} |")
    lines+=["","Lower NLL, KL or state error favors calibration; higher top-one agreement favors calibration. Only observed-token NLL is primary. Omitting a source is a descriptive sensitivity check. All estimates are conditional on the selected windows; an interval crossing zero does not establish equivalence.",""]
    dest=OUT/f"{size}_native_report.md";body="\n".join(lines)
    if dest.exists() and dest.read_text(encoding="utf-8")!=body:raise ValueError("earlier report differs")
    dest.write_bytes(body.encode("utf-8"))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("size",choices=("small","large"));scorecard(parser.parse_args().size)

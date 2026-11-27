"""Summarize the archived calibration scores by all vector families."""
import json
import math
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/"evidence/2026-11-24-calibrated-allocation"
rows={}
for size in ("small","large"):
    record=json.loads((OUT/f"{size}_selection.json").read_bytes())
    scores=record["scores"];chosen=set(record["selected"]);total=math.fsum(scores.values())
    families={}
    for n,value in scores.items():
        fam=n.split(".",2)[2] if n.startswith("blocks.") else n
        families.setdefault(fam,[]).append((value,n in chosen))
    for fam,entries in families.items():
        rows.setdefault(fam,{})[size]=(sum(selected for _,selected in entries),len(entries),
                                       100*math.fsum(value for value,_ in entries)/total)
    if sum(len(e) for e in families.values())!=record["eligible"]:
        raise ValueError("unassigned vector")
report=["# Concentration of the local sensitivity measure","",
        "Every eligible BF16 vector is included; column shares use the sum of the archived mean squared directional derivatives on all eight calibration snippets as denominator. Selections count vectors chosen / available. This is a descriptive breakdown of the frozen rule, not an end-to-end attribution of loss.","",
        "| Parameter family | 0.1B selected | 0.1B share | 2.9B selected | 2.9B share |",
        "| --- | ---: | ---: | ---: | ---: |"]
for fam,by in sorted(rows.items()):
    vals=[]
    for size in ("small","large"):
        a,b,x=by[size];vals.extend((f"{a}/{b}",f"{x:.4f}%"))
    report.append("| "+fam+" | "+" | ".join(vals)+" |")
report+=["","The two input-normalization vectors (ln0 weight and bias) account for 6.29% at 0.1B but 95.85% at 2.9B. Conversely, the family of attention-normalization biases accounts for 90.02% at 0.1B but 2.07% at 2.9B. Both masks select all of those biases. Selection frequency and share of the local score measure different things.",""]
dest=OUT/"FAMILIES.md";body="\n".join(report)
if dest.exists() and dest.read_text(encoding="utf-8")!=body:raise ValueError("saved family summary differs")
dest.write_bytes(body.encode("utf-8"))

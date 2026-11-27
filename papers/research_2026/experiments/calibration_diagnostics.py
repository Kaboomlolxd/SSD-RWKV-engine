"""Exploratory robustness summaries; never changes the frozen selected masks."""
import collections,json,statistics
from pathlib import Path
from calibrated_data import OUT,orig

def main():
    cal=orig.read(OUT/"calibration_windows.json")
    tasks=orig.read(OUT/"task_pairs.json")
    keep=[i for i,r in enumerate(tasks) if len(r["good"])==len(r["bad"])]
    result={"scope":"Post-freeze descriptive diagnostics, no reselection for scoring","equal_token_length_pairs":len(keep),"checkpoints":{}}
    for size in ("small","large"):
        sel=orig.read(OUT/f"{size}_selection.json");real=set(sel["selected"]);g=sel["per_window_derivatives"]
        s=result["checkpoints"][size]={}
        s["omitting_calibration_source"]={}
        for src in dict.fromkeys(r["source"] for r in cal):
            idx=[j for j,r in enumerate(cal) if r["source"]!=src]
            top=sorted(g,key=lambda n:(-statistics.mean(g[n][j]**2 for j in idx),n))[:len(real)]
            s["omitting_calibration_source"][src]=len(real & set(top))
        s["equal_length_task"]={}
        for policy in ("source","uniform","norm","calibrated"):
            path=OUT/f"task_{size}_{policy}.json"
            rec=orig.read(path)
            assert rec["protocol_sha256"]==orig.sha(OUT/"protocol.json") and [(t["source"],t["row"]) for t in rec["pairs"]]==[(t["source"],t["row"]) for t in tasks]
            s["equal_length_task"][policy]=sum(rec["pairs"][i]["good"]>rec["pairs"][i]["bad"] for i in keep)
    dest=OUT/"additional_diagnostics.json"
    if dest.exists():
        if orig.read(dest)!=result:raise ValueError("diagnostic drift")
    else:orig.write(dest,result)

if __name__=="__main__":main()

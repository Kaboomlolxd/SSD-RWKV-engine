"""Independent verification, with the standard library, of the archived primary and fidelity contrasts."""
from __future__ import annotations
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def close(a,b):
    return math.isclose(a,b,abs_tol=2e-12,rel_tol=2e-12)

def main(folder):
    load=lambda n: json.loads((folder/n).read_text(encoding="utf-8"))
    digest=lambda n: hashlib.sha256((folder/n).read_bytes()).hexdigest()
    ids=load("evidence_hashes.json")
    expected = {f'{size}_{pol}.json' for size in ('small','large') for pol in ('fp16','control','norm','uniform')} | {'windows.json','protocol.json','analysis.json'}
    require(set(ids)==expected,'incomplete hash inventory')
    for n,h in ids.items(): require(digest(n)==h,n)
    p,w,a=load("protocol.json"),load("windows.json"),load("analysis.json")
    require(digest("windows.json")==p["windows_sha256"] and digest("protocol.json")==a["protocol_sha256"],"input identity")
    require(len(w)==len({row["id"] for row in w})==12 and sum(len(row["targets"]) for row in w)==576,"window inventory")
    sources=list(dict.fromkeys(row["source"] for row in w))
    for src in sources:
        rows=[r for r in w if r["source"]==src]
        spans=sorted((r["target_offset"]-256,r["target_offset"]+48) for r in rows)
        require(len(rows)==3 and all(i[1]<=j[0] for i,j in zip(spans,spans[1:])),"overlapping windows")
    for size in ("small","large"):
        rec={pol:load(f"{size}_{pol}.json") for pol in ("fp16","norm","control","uniform")}
        norm,control=[p["packs"][size][pol] for pol in ("norm","control")]
        require(all(norm[key]==control[key] for key in ("record_bytes","payload_bytes")),"unequal budget")
        require(not set(norm["dense_names"]) & set(control["dense_names"]) and
                len(norm["dense_names"])==len(control["dense_names"]),"unmatched allocation")
        vals={}
        for pol,q in rec.items():
            require(q["protocol_sha256"]==digest("protocol.json") and q["checkpoint"]==size and q["policy"]==pol,"record identity")
            require(len(q["windows"])==24,"incomplete run")
            if pol!="fp16":
                require(len(q["prefix_replay_max_abs"])==3 and max(q["prefix_replay_max_abs"])<=.005,"row alignment")
            for j,h in enumerate((32,256)):
                nums=[]
                for i,row in enumerate(w):
                    r,ref=(data["windows"][2*i+j] for data in (q,rec["fp16"]))
                    require((r["id"],r["source"],r["context"],r["target"])==(row["id"],row["source"],h,row["targets"]),"target pairing")
                    require(r["reference_sha256"]==ref["reference_sha256"] and r["ref_top1"]==ref["top1"],"reference pairing")
                    require(all(len(r[k])==48 for k in ("top1","ref_top1","nll","kl_ref_to_candidate")),"missing values")
                    require(min(r["nll"])>=0 and min(r["kl_ref_to_candidate"])>=-1e-12 and r["state_rel_l2"]>=0,"metric domain")
                    nums.append([st.fmean(r["nll"]),st.fmean(r["kl_ref_to_candidate"]),
                                 st.fmean(x==y for x,y in zip(r["top1"],ref["top1"])),r["state_rel_l2"]])
                vals[pol,h]=nums
                report=a["checkpoints"][size]["metrics"][f"{pol}_{h}"]
                for k,key in enumerate(("nll","kl","top1_agreement","mean_terminal_rel_l2")):
                    require(close(st.fmean(x[k] for x in nums),report[key]),key)
        for j,key in enumerate(("nll","kl","top1","state")):
            for h in (32,256):
                effects=[x[j]-y[j] for x,y in zip(vals["norm",h],vals["control",h])]
                saved=a["checkpoints"][size][f"{key}_norm_minus_control_{h}"]
                require(all(close(x,y) for x,y in zip(effects,saved["window_deltas"])) and close(st.fmean(effects),saved["mean"]),"paired contrasts")
                if j==0:
                    print(f"{size} context={h} NLL(norm-control)={st.fmean(effects):+.7f}; {sum(v<0 for v in effects)}/12 lower")
        for h in (32,256):
            require(all(close(a,0) and b==1 and c==0 for _,a,b,c in vals["fp16",h]),"non-identity reference")
    print(f"Verified {len(ids)} file digests and all 192 window/horizon/configuration records.")
    print("To regenerate the protocol's 5,000-resample intervals, use matched_budget.py analyze with NumPy.")

if __name__=="__main__":
    main(Path(sys.argv[1]))


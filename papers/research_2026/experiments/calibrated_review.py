"""Recompute all comparisons from raw records, bootstrap paired items within source, and report discordances."""
import argparse,collections,json,math
from pathlib import Path
import numpy as np
from calibrated_data import orig,OUT


def paired(a,src):
    a=np.asarray(a,dtype="f8")
    if not np.isfinite(a).all():raise ValueError("nonfinite contrast")
    groups={s:[i for i,x in enumerate(src) if x==s] for s in dict.fromkeys(src)}
    rng=np.random.default_rng(2026112424)
    ix=np.concatenate([rng.choice(v,(5000,len(v)),replace=True) for v in groups.values()],axis=1)
    return dict(mean=float(a.mean()),conditional95=np.quantile(a[ix].mean(1),[.025,.975]).tolist(),
                source_means={s:float(a[ids].mean()) for s,ids in groups.items()},deltas=a.tolist())


def main(size,phase):
    ph=orig.sha(OUT/"protocol.json");par=orig.sha(orig.OUT/"protocol.json")
    data={}; result=dict(checkpoint=size,phase=phase,protocol_sha256=ph,inputs={})
    def load(path):
        result["inputs"][path.name]=orig.sha(path)
        return orig.read(path)
    sel=load(OUT/f"{size}_selection.json");pack=load(OUT/f"{size}_pack.json")
    old=orig.read(orig.OUT/"protocol.json")["packs"][size]["norm"]
    rank=sorted(sel["scores"],key=lambda n:(-sel["scores"][n],n))
    assert sorted(rank[:len(old["dense_names"])])==sel["selected"]
    for n,ds in sel["per_window_derivatives"].items():
        assert len(ds)==8 and math.isclose(sum(x*x for x in ds)/8,sel["scores"][n],rel_tol=1e-12)
    assert sel["protocol_sha256"]==ph==pack["protocol_sha256"]
    assert (pack["record_bytes"],pack["payload_bytes"])==(old["record_bytes"],old["payload_bytes"])
    assert pack["selection_sha256"]==orig.sha(OUT/f"{size}_selection.json")
    result["norm_vectors_selected"]=len(set(sel["selected"])&set(old["dense_names"]))
    result["budget_vectors"]=len(sel["selected"]);result["eligible"]=len(rank);result["payload_bytes"]=pack["payload_bytes"]
    if phase=="task":
        targets=load(OUT/"task_pairs.json");src=[r["source"] for r in targets]
        assert len(targets)==256 and all(x==64 for x in collections.Counter(src).values())
        scores={};result["policies"]={};result["discordances"]={}
        for pol in ("source","uniform","norm","calibrated"):
            d=load(OUT/f"task_{size}_{pol}.json")
            assert (d["protocol_sha256"],d["checkpoint"],d["policy"])==(ph,size,pol)
            assert [(r["source"],r["row"]) for r in d["pairs"]]==[(r["source"],r["row"]) for r in targets]
            m=np.array([r["good"]-r["bad"] for r in d["pairs"]]); assert np.isfinite(m).all()
            scores[pol]=m;result["policies"][pol]=dict(correct=int((m>0).sum()),ties=int((m==0).sum()),accuracy=float((m>0).mean()),mean_margin=float(m.mean()),accuracy_by_source={s:float((m[np.array(src)==s]>0).mean()) for s in dict.fromkeys(src)})
        for a,b in (("calibrated","norm"),("norm","uniform"),("calibrated","uniform")):
            aa,bb=scores[a]>0,scores[b]>0; key=a+"_minus_"+b
            result[key]={"accuracy":paired(aa.astype(int)-bb.astype(int),src),"margin":paired(scores[a]-scores[b],src)}
            result["discordances"][key]=dict(only_first=int((aa&~bb).sum()),only_second=int((bb&~aa).sum()))
    elif phase=="probe":
        result["policies"]={}
        for pol in ("source","uniform","norm","calibrated"):
            d=load(OUT/f"probe_{size}_{pol}.json");assert (d["protocol_sha256"],d["checkpoint"],d["policy"])==(ph,size,pol)
            r=d["rows"];assert len({x["source"] for x in r})==4==len(r)
            result["policies"][pol]=dict(same_preference=sum((x["native_margin"]>0)==(x["decoded_margin"]>0) for x in r),max_abs_margin_error=max(abs(x["native_margin"]-x["decoded_margin"]) for x in r))
    else:
        w=orig.read(orig.OUT/"windows.json");src=[v["source"] for v in w]
        assert len(w)==12 and all(len(v["targets"])==48 for v in w)
        result["policies"]={}
        gold=load(orig.OUT/f"{size}_fp16.json")["windows"][1::2]
        for pol in ("fp16","uniform","control","norm","calibrated"):
            if pol=="calibrated":
                d=load(OUT/f"{size}_native.json"); rows=d["windows"]
                assert d["protocol_sha256"]==ph and d["parent_protocol_sha256"]==par and d["pack_sha256"]==pack["files"]["weights.bin"]
            else:
                d=load(orig.OUT/f"{size}_{pol}.json"); rows=d["windows"][1::2]
                assert d["protocol_sha256"]==par
            assert (d["checkpoint"],d["policy"])==(size,pol)
            if pol!="fp16":assert len(d["prefix_replay_max_abs"])==3 and max(d["prefix_replay_max_abs"])<=.005
            assert len(rows)==len(w)
            stats=[]
            for row,win,ref in zip(rows,w,gold):
                assert (row["id"],row["context"],row["source"],row["target"],row["ref_top1"],row["reference_sha256"])==(win["id"],256,win["source"],win["targets"],ref["top1"],ref["reference_sha256"])
                assert all(len(row[k])==48 for k in ("nll","kl_ref_to_candidate","top1","ref_top1"))
                stats.append([np.mean(row["nll"]),np.mean(row["kl_ref_to_candidate"]),np.equal(row["top1"],row["ref_top1"]).mean(),row["state_rel_l2"]])
            data[pol]=np.array(stats);assert np.isfinite(data[pol]).all()
            result["policies"][pol]=dict(zip(["nll","kl","top1","state"],data[pol].mean(0).tolist()))
        result["calibrated_minus_norm"]={key:paired(data["calibrated"][:,j]-data["norm"][:,j],src) for j,key in enumerate(("nll","kl","top1","state"))}
    dest=OUT/f"{size}_{phase}_analysis.json"
    if dest.exists():
        if json.loads(dest.read_bytes())!=result:raise ValueError("Archived analysis differs")
    else:orig.write(dest,result)
    print(size,phase,result.get("calibrated_minus_norm",{}).get("nll",{}).get("mean",None),result.get("policies",{}),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("size",choices=["small","large"]);ap.add_argument("phase",choices=["task","native","probe"])
    a=ap.parse_args();main(a.size,a.phase)

"""Frozen whole-pack experiment. See the accompanying README for inputs, commands and estimands."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import urllib.request
import zipfile

from build_budget_packs import BASE, WORK, ROOT, location
import practical_deployment as old

OUT = ROOT / "papers/research_2026/evidence/2026-11-24-matched-budget"
GUT = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
SOURCES = {"emma": (GUT,"gutenberg/austen-emma.txt"), "moby": (GUT,"gutenberg/melville-moby_dick.txt"),
           "http": ("https://www.rfc-editor.org/rfc/rfc9110.txt",None),
           "python": ("https://raw.githubusercontent.com/python/cpython/v3.13.0/Doc/whatsnew/3.13.rst",None)}
H = (32,256)
T = 48
POLICIES = ("fp16","uniform","control","norm")
DLL = ROOT/"backends/rwkvcpp_ref/build/bin/librwkv.dll"
read, write, sha = old.read, old.write_new, old.digest
CFG = {"device":"cpu","strategy":"cpu fp32","backend":"rwkvcpp","cache_format":"none",
       "decode_disk_cache":"0","prefetch_enabled":False,"state_cache":False,"residency_policy":"static"}


def model(size):
    return ROOT / "test_model" / (BASE[size]+"-FP16.bin")


def checkpoint(size):
    return ROOT / "test_model" / (BASE[size]+".pth")


def prepare(out, work):
    import torch
    sys.path.insert(0,str(ROOT/"backends/rwkvcpp_ref/python"))
    from rwkv_cpp.rwkv_world_tokenizer import get_world_tokenizer_v20230424
    _,encode=get_world_tokenizer_v20230424()
    if (out/"protocol.json").exists():
        raise FileExistsError(out)
    sources,windows={},[]
    for index,(name,(url,member)) in enumerate(SOURCES.items()):
        local=work/"text"/(name+".txt")
        local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists():
            with urllib.request.urlopen(url,timeout=30) as response:
                data=response.read()
            if member:
                data=zipfile.ZipFile(io.BytesIO(data)).read(member)
            local.write_bytes(data)
        encoding="latin-1" if member else "utf-8"
        tokens=encode(local.read_text(encoding=encoding))
        sources[name]={"url":url,"member":member,"sha256":sha(local),"encoding":encoding,"token_count":len(tokens)}
        rng=random.Random(2026112417+index)
        lo,hi=len(tokens)//10,len(tokens)*9//10
        for k in range(3):
            a,b=lo+k*(hi-lo)//3,lo+(k+1)*(hi-lo)//3
            target=rng.randint(a+max(H),b-T)
            windows.append({"id":name+"_"+str(k),"source":name,"target_offset":target,
                            "context":tokens[target-max(H):target],"targets":tokens[target:target+T]})
    packs,inputs={},{}
    for size in BASE:
        state=torch.load(checkpoint(size),mmap=True,weights_only=True,map_location="cpu")
        inputs[size]={"pth_sha256":sha(checkpoint(size)),"fp16_sha256":sha(model(size))}
        picks=read(work/size/"selection.json")
        layout,reference={},{}
        packs[size]={}
        for policy in ("uniform","norm","control"):
            path=location(work,size,policy)
            man=read(path/"manifest.json")
            blob=path/"weights.bin"
            if man["meta"]["scale_group_size"]!=32 or sha(blob)!=man["meta"]["weights_sha256"]:
                raise ValueError("Wrong pack codec or hash")
            if set(e["name"] for e in man["tensors"])!=set(state) or len(man["tensors"])!=len(state):
                raise ValueError("Incomplete inventory")
            codec={e["name"] for e in man["tensors"] if e["dequant"]=="none"}
            if codec!=set(picks[policy]):
                raise ValueError("Wrong preserved set")
            rec_bytes=0
            with blob.open("rb") as f:
                for e in man["tensors"]:
                    n=e["name"]
                    shape=(e["shape"],e["dtype"],e["layer_id"],e["alignment"],e["residency"])
                    f.seek(e["offset"]); data=f.read(e["length"])
                    if len(data)!=e["length"]:
                        raise ValueError(n)
                    rec_bytes+=len(data)
                    if policy=="uniform":
                        layout[n]=shape
                        reference[n]=hashlib.sha256(data).digest()
                    if layout[n]!=shape:
                        raise ValueError(n)
                    if n in codec:
                        if data!=state[n].contiguous().view(torch.uint16).numpy().tobytes():
                            raise ValueError("Source BF16 mismatch: "+n)
                    elif e["dequant"]!="scale_u8_grouped" or data[:8]!=b"SG8\x01\x20\0\0\0" or hashlib.sha256(data).digest()!=reference[n]:
                        raise ValueError("Quantized record mismatch: "+n)
            ids={f.name:sha(f) for f in [path/"manifest.json",path/"meta.json"]+list(path.glob("quality_certificate.json"))}
            packs[size][policy]={"files":ids|{"weights.bin":man["meta"]["weights_sha256"]},
                "payload_bytes":blob.stat().st_size,"record_bytes":rec_bytes,
                "tensor_count":len(state),"dense_names":sorted(codec)}
        for key in ("payload_bytes","record_bytes"):
            if packs[size]["norm"][key]!=packs[size]["control"][key]:
                raise ValueError("Unequal allocation: "+size+" "+key)
        del state
    code={f.relative_to(ROOT).as_posix():sha(f) for folder in (ROOT/"rwkv_ssd",ROOT/"backends/rwkvcpp_ref/python")
          for f in folder.rglob("*.py")}
    for f in (Path(__file__), Path(__file__).with_name("build_budget_packs.py"), Path(old.__file__),
              ROOT/"backends/rwkvcpp_ref/python/rwkv_cpp/rwkv_vocab_v20230424.txt", DLL):
        code[f.relative_to(ROOT).as_posix()]=sha(f)
    write(out/"windows.json",windows)
    write(out/"protocol.json",{"freeze_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "scope":"Same team and host, follow-up designed with earlier results known. Four evaluation files unused in earlier paper studies. Pretraining overlap unknown; no external preregistration.",
        "primary":"For each checkpoint separately at context 256, mean paired window NLL(norm)-NLL(control). Negative favours norms. Report both and all windows. No equivalence/superiority margin.",
        "secondary":"Same contrast at context 32, difference between horizons on identical targets, and all policies vs FP16: NLL, mean KL(FP16 || candidate), top-1 agreement and terminal state relative L2. No stopping, filtering or timing claims.",
        "sampling":"Three disjoint strata per source inside central 80% of token stream, random.Random(2026112417 + source index), uniform feasible start. One 48-token continuation per stratum; both contexts are nested prefixes ending immediately before the same target.",
        "inference":"All 12 windows, both native checkpoints, four policies, two reset horizons. Ordinary FP16 resident and diagnostic complete g32 layer-streaming. No new quality certificates. Records use all positions, finite logits/states, independent prefix replay on fixed short probe for batched scoring (maximum abs logit error <=0.005).",
        "uncertainty":"Within each of four fixed sources resample three windows with replacement, 5000 draws, numpy default_rng(2026112419), same indices for both horizons; percentile 95% descriptive conditional on sources.",
        "selection":"Preselected same-width BF16 non-normalization vectors; fixed per-block random draw incl. output-norm budget in final block. Same record bytes and whole aligned weights.bin bytes. Metadata sizes need not match; a single allocation, not RWKVQuant or an optimum.",
        "windows_sha256":sha(out/"windows.json"),"horizons":H,"targets":T,"order":POLICIES,
        "sources":sources,"packs":packs,"inputs":inputs,"code_sha256":code,"env":old.ENV,"cfg":CFG,
        "python":sys.version,"torch":torch.__version__,"platform":platform.platform(),
        "git_head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()})
    print("Frozen: 12 continuations x 48 targets x 2 horizons, both checkpoints.",flush=True)


def logp(x):
    import numpy as np
    z=np.asarray(x,dtype=np.float64)
    if z.ndim!=2 or not np.isfinite(z).all():
        raise ValueError("Invalid logit matrix")
    z=z-z.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))


def run(out,work,size,policy):
    import numpy as np
    import torch
    from rwkv_ssd.backends.rwkvcpp import RWKVCppBackend
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.layer_keys import manifest_block_layers
    p=read(out/"protocol.json")
    if any(sha(ROOT/n)!=h for n,h in p["code_sha256"].items()) or sha(out/"windows.json")!=p["windows_sha256"] or sha(model(size))!=p["inputs"][size]["fp16_sha256"]:
        raise ValueError("Frozen input mismatch")
    destination=out/f"{size}_{policy}.json"
    if destination.exists():
        raise FileExistsError(destination)
    cache=work/"reference"/size
    cache.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    eng=None
    if policy=="fp16":
        b=RWKVCppBackend(); b.load(str(model(size)),"cpu fp32","cpu")
    else:
        refrec=read(out/f"{size}_fp16.json")
        if refrec["protocol_sha256"]!=sha(out/"protocol.json"):
            raise ValueError("Reference from different run")
        path=location(work,size,policy)
        if any(sha(path/n)!=h for n,h in p["packs"][size][policy]["files"].items()):
            raise ValueError("Candidate artifact changed")
        if not (path/"quality_certificate.json").exists():
            os.environ["RWKV_ALLOW_UNCERTIFIED_TRINITY"]="1"  # diagnostic scoring only
        eng=InferenceEngine(EngineConfig(pack_dir=path,checkpoint_path=str(model(size)),mode="streaming",**CFG))
        eng.load(); b=eng.backend
        if eng.config.pack_dir.resolve()!=path.resolve() or not b._native_layer_streaming_active() or not b._model.supports_native_u8:
            raise ValueError("Unexpected execution path")
        args=(eng._get_or_create_streaming_provider(),eng.manifest.by_layer(),manifest_block_layers(eng.manifest),None)
        b._load_layer_global_weights(args[0],args[1])
    if Path(b._dll).resolve()!=DLL.resolve():
        raise ValueError("Unexpected native DLL")
    try:
        rec={"checkpoint":size,"policy":policy,"protocol_sha256":sha(out/"protocol.json"),
             "diagnostic_uncertified":"RWKV_ALLOW_UNCERTIFIED_TRINITY" in os.environ,"windows":[]}
        if eng:
            probe=[123,456,789,321]
            b._layer_reset_state(None)
            batch=b._layer_advance_sequence(probe,*args,score_last=3)
            errors=[]
            for j in range(3):
                b._layer_reset_state(None)
                gold=b._layer_advance_sequence(probe[:j+2],*args)
                errors.append(float(np.abs(batch[j]-gold).max()))
            if not all(math.isfinite(x) and x<=0.005 for x in errors):
                raise ValueError(f"Prefix replay mismatch: {errors}")
            rec["prefix_replay_max_abs"]=errors
        for w in read(out/"windows.json"):
            for h in H:
                context,tgt=w["context"][-h:],w["targets"]
                if policy=="fp16":
                    z,state=b._model.eval_sequence_in_chunks(context,None,None,None,use_numpy=True)
                    scores=[z.copy()]
                    for token in tgt[:-1]:
                        z,state=b._model.eval(token,state,None,None,use_numpy=True); scores.append(z.copy())
                    scores=np.asarray(scores)
                else:
                    b._layer_reset_state(None)
                    scores=b._layer_advance_sequence(context+tgt[:-1],*args,score_last=len(tgt))
                    state=b._layer_flat_state()
                if scores.shape!=(T,65536) or not np.isfinite(state).all():
                    raise ValueError("Wrong shape or nonfinite state")
                ref_file=cache/f"{w['id']}-{h}.npz"
                if policy=="fp16":
                    with ref_file.open("xb") as f:
                        np.savez(f,logits=scores,state=state)
                    ident=sha(ref_file); ref=scores; refstate=state
                else:
                    refw=refrec["windows"][len(rec["windows"])]
                    ident=sha(ref_file)
                    if (refw["id"],refw["context"],refw["reference_sha256"])!=(w["id"],h,ident):
                        raise ValueError("Reference cache mismatch")
                    with np.load(ref_file,allow_pickle=False) as f:
                        ref,refstate=f["logits"],f["state"]
                lp,rp=logp(scores),logp(ref)
                if state.shape!=refstate.shape:
                    raise ValueError("Incompatible native state")
                sn=np.linalg.norm(refstate.astype(np.float64))
                row={"id":w["id"],"source":w["source"],"context":h,"reference_sha256":ident,
                     "state_rel_l2":float(np.linalg.norm(state.astype(np.float64)-refstate)/sn),
                     "target":tgt,"nll":(-lp[np.arange(T),tgt]).tolist(),
                     "kl_ref_to_candidate":(np.exp(rp)*(rp-lp)).sum(axis=1).tolist(),
                     "top1":scores.argmax(axis=1).tolist(),"ref_top1":ref.argmax(axis=1).tolist()}
                rec["windows"].append(row)
            print(size,policy,w["id"],flush=True)
        write(destination,rec)
    finally:
        (eng or b).close()


def analyze(out):
    import numpy as np
    windows=read(out/"windows.json"); p=read(out/"protocol.json"); ph=sha(out/"protocol.json")
    if sha(out/"windows.json")!=p["windows_sha256"] or len(windows)!=12:
        raise ValueError("Wrong windows")
    sources=[w["source"] for w in windows]
    group=[[i for i,s in enumerate(sources) if s==g] for g in dict.fromkeys(sources)]
    if len(group)!=4 or any(len(g)!=3 for g in group):
        raise ValueError("Unexpected strata")
    rng=np.random.default_rng(2026112419)
    idx=np.concatenate([rng.choice(g,(5000,3),replace=True) for g in group],axis=1)
    def contrast(a):
        return {"mean":float(a.mean()),"conditional95":np.quantile(a[idx].mean(axis=1),[.025,.975]).tolist(),
                "window_deltas":a.tolist(),"source_means":{sources[g[0]]:float(a[g].mean()) for g in group}}
    summary={"protocol_sha256":ph,"unique_targets":12*T,"per_checkpoint_policy_horizon":12*T,"checkpoints":{}}
    for size in BASE:
        mat={}; summary["checkpoints"][size]=s={"metrics":{}}
        for pol in POLICIES:
            r=read(out/f"{size}_{pol}.json")
            if (r["checkpoint"],r["policy"],r["protocol_sha256"],len(r["windows"]))!=(size,pol,ph,24):
                raise ValueError("Wrong record")
            for j,h in enumerate(H):
                a=[]
                for i,w in enumerate(windows):
                    row=r["windows"][2*i+j]
                    if (row["id"],row["context"],row["target"])!=(w["id"],h,w["targets"]):
                        raise ValueError("Wrong targets")
                    if any(len(row[k])!=T for k in ("nll","kl_ref_to_candidate","top1","ref_top1")):
                        raise ValueError("Missing token scores")
                    a.append([np.mean(row["nll"]),np.mean(row["kl_ref_to_candidate"]),
                        np.mean(np.array(row["top1"])==row["ref_top1"]),row["state_rel_l2"]])
                a=np.asarray(a)
                if not np.isfinite(a).all(): raise ValueError("Invalid statistics")
                mat[pol,h]=a
                s["metrics"][f"{pol}_{h}"]=dict(zip(("nll","kl","top1_agreement","mean_terminal_rel_l2"),a.mean(0).tolist()))
        for j,metric in enumerate(("nll","kl","top1","state")):
            ds=[mat["norm",h][:,j]-mat["control",h][:,j] for h in H]
            for h,d in zip(H,ds): s[f"{metric}_norm_minus_control_{h}"]=contrast(d)
            s[f"{metric}_paired_horizon_interaction"]=contrast(ds[1]-ds[0])
    write(out/"analysis.json",summary)
    write(out/"evidence_hashes.json",{f.name:sha(f) for f in sorted(out.glob("*.json"))})
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["prepare","run","score","analyze"])
    ap.add_argument("--out",type=Path,default=OUT); ap.add_argument("--work",type=Path,default=WORK)
    ap.add_argument("--size",choices=list(BASE)); ap.add_argument("--policy",choices=POLICIES)
    a=ap.parse_args(); old.controlled_env()
    if a.phase=="prepare": prepare(a.out.resolve(),a.work.resolve())
    elif a.phase=="analyze": analyze(a.out)
    elif a.phase=="score": run(a.out.resolve(),a.work.resolve(),a.size,a.policy)
    else:
        for size in BASE:
            for pol in POLICIES:
                subprocess.run([sys.executable,"-u",__file__,"score","--out",str(a.out.resolve()),"--work",str(a.work.resolve()),
                                "--size",size,"--policy",pol],check=True,cwd=ROOT)
        analyze(a.out)


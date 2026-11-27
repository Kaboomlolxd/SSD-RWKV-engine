"""Directional loss calibration, byte-verified allocation, and batched BLiMP scoring.

Calibration uses layerwise recomputation to avoid retaining a full FP32 model
or its backward graph. Each gate is independent across snippets, so one
backward sweep returns separate directional derivatives for every example.
"""
import argparse,contextlib,hashlib,json,math,os,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from calibrated_data import OUT,WORK,orig,NOW


def protocol():
    p=orig.read(OUT/"protocol.json")
    for n,h in p["code"].items():
        if orig.sha(Path(__file__).with_name(n))!=h:raise ValueError("Changed study code: "+n)
    for n,key in [("calibration_windows.json","windows_sha256"),("task_pairs.json","task_sha256")]:
        if orig.sha(OUT/n)!=p[key]:raise ValueError(n)
    if orig.sha(orig.OUT/"protocol.json")!=p["parent_protocol_sha256"]:raise ValueError("parent protocol")
    return p


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    if path.exists():raise FileExistsError(path)
    with tmp.open("w",encoding="utf-8") as f:json.dump(obj,f,indent=2,allow_nan=False);f.write("\n")
    os.replace(tmp,path)


def location(size,policy):
    return WORK/size/"pack" if policy=="calibrated" else orig.location(orig.WORK,size,policy)


class Weights:
    def __init__(self,size,policy):
        self.policy=policy; self.size=size
        self.sd=None;self.f=None
        p=protocol(); base=orig.read(orig.OUT/"protocol.json")
        if policy=="source":
            source=orig.checkpoint(size)
            if orig.sha(source)!=p["reference"][size]["pth_sha256"]:raise ValueError("source identity")
            self.sd=torch.load(source,weights_only=True,mmap=True,map_location="cpu")
        path=location(size,"uniform" if policy=="source" else policy)
        expected=(orig.read(OUT/f"{size}_pack.json")["files"] if policy=="calibrated" else base["packs"][size]["uniform" if policy=="source" else policy]["files"])
        if any(orig.sha(path/n)!=h for n,h in expected.items()):raise ValueError("pack identity")
        d=orig.read(path/"manifest.json")
        self.meta=d["meta"];self.e={r["name"]:r for r in d["tensors"]};self.f=(path/"weights.bin").open("rb")
        self.width=self.meta["n_embd"];self.layers=self.meta["n_layer"]
        self.eligible=sorted(n for n,e in self.e.items() if e["dtype"]=="bfloat16" and [a for a in e["shape"] if a!=1]==[self.width])
    def close(self):
        self.f.close();self.sd=None
    def raw(self,n,first=0,stop=None):
        # Tensor interval is in scalar coordinates; all requested slices are g32 aligned.
        e=self.e[n];total=math.prod(e["shape"]);stop=total if stop is None else stop
        if not 0<=first<stop<=total or first%32 or (stop%32 and stop!=total):raise ValueError("unaligned read")
        f=self.f;start=e["offset"];length=stop-first
        if e["dequant"]=="none":
            if e["dtype"]!="bfloat16" or e["length"]!=2*total:raise ValueError("dense shape/type")
            f.seek(start+2*first)
            return torch.from_numpy(np.frombuffer(f.read(2*length),dtype="<u2").copy()).view(torch.bfloat16).float()
        f.seek(start)
        if e["dequant"]!="scale_u8_grouped" or f.read(8)!=b"SG8\x01\x20\x00\x00\x00":raise ValueError(n)
        groups=(total+31)//32
        if e["length"]!=8+8*groups+total:raise ValueError("record length")
        f.seek(start+8+8*(first//32)); scales=np.frombuffer(f.read(8*((length+31)//32)),dtype="<f4").reshape(-1,2)
        f.seek(start+8+groups*8+first); q=np.frombuffer(f.read(length),dtype="u1")
        if length%32:raise ValueError("unsupported tensor tail")
        a=q.reshape(-1,32).astype("f4")
        a*=((scales[:,1]-scales[:,0])*np.float32(1/255))[:,None];a+=scales[:,0,None]
        return torch.from_numpy(a.reshape(-1))
    def weight(self,n):
        if self.sd is not None:return self.sd[n].float().squeeze()
        return self.raw(n).reshape(self.e[n]["shape"]).squeeze()
    def rows(self,n,lo,hi):
        if self.sd is not None:return self.sd[n][lo:hi].float()
        width=self.width
        return self.raw(n,lo*width,hi*width).view(hi-lo,width)
    def embed(self,ids):
        unique,inv=ids.reshape(-1).unique(return_inverse=True)
        if self.sd is not None: table=self.sd["emb.weight"][unique].float()
        else:table=torch.cat([self.rows("emb.weight",i,i+1) for i in unique.tolist()])
        return table[inv].reshape(*ids.shape,self.width)
    def block(self,i):
        prefix=f"blocks.{i}."
        return {n[len(prefix):]:self.weight(n) for n in self.e if n.startswith(prefix) and ".ln0." not in n}


def norm(x,v,p):
    return F.layer_norm(x,(x.shape[-1],))*v[p+".weight"]+v[p+".bias"]


def block(x,v,vfirst):
    B,T,C=x.shape
    H,N=v["att.r_k"].shape
    z=norm(x,v,"ln1");diff=F.pad(z[:,:-1],(0,0,1,0))-z
    mix=lambda name:z+diff*v["att.x_"+name]
    mat=lambda a,k:F.linear(a,v["att."+k+".weight"])
    r=mat(mix("r"),"receptance")
    w=torch.exp(-.606531*torch.sigmoid(v["att.w0"]+torch.tanh(mix("w")@v["att.w1"])@v["att.w2"]))
    k=mat(mix("k"),"key");xv=mix("v");value=mat(xv,"value")
    a=torch.sigmoid(v["att.a0"]+(mix("a")@v["att.a1"])@v["att.a2"])
    g=torch.sigmoid(mix("g")@v["att.g1"])@v["att.g2"]
    kk=F.normalize((k*v["att.k_k"]).reshape(B,T,H,N),dim=-1)
    k=(k*(1+(a-1)*v["att.k_a"])).reshape(B,T,H,N)
    if vfirst is None:vfirst=value
    else:value=value+(vfirst-value)*torch.sigmoid(v["att.v0"]+(xv@v["att.v1"])@v["att.v2"])
    value=value.reshape(B,T,H,N);r=r.reshape_as(value);w=w.reshape_as(value);a=a.reshape_as(value)
    state=x.new_zeros(B,H,N,N);outputs=[]
    for j in range(T):
        u=kk[:,j]; val=value[:,j]
        # Associativity avoids a head-size cubed product for the rank-one term.
        left=state@(-u).unsqueeze(-1)
        state=state*w[:,j].unsqueeze(-2)+left*(u*a[:,j]).unsqueeze(-2)+val.unsqueeze(-1)*k[:,j].unsqueeze(-2)
        outputs.append((state@r[:,j].unsqueeze(-1)).squeeze(-1))
    y=F.layer_norm(torch.stack(outputs,1),(N,),eps=64e-5).reshape(B,T,C)
    y=y*v["att.ln_x.weight"]+v["att.ln_x.bias"]
    bonus=((r*k*v["att.r_k"]).sum(-1,keepdim=True)*value).reshape(B,T,C)
    x=x+mat((y+bonus)*g,"output")
    z=norm(x,v,"ln2");d=F.pad(z[:,:-1],(0,0,1,0))-z
    ff=F.relu(F.linear(z+d*v["ffn.x_k"],v["ffn.key.weight"])).square()
    return x+F.linear(ff,v["ffn.value.weight"]),vfirst


def head_gradient(m,h,target):
    # Exact full-vocabulary CE and its gradient, shard by vocabulary to bound RAM.
    B,T,C=h.shape; y=h.detach().reshape(-1,C); tar=target.reshape(-1)
    vmax=m.e["head.weight"]["shape"][0]; lse=torch.full((len(y),),-torch.inf); good=torch.zeros_like(lse)
    for j in range(0,vmax,2048):
        w=m.rows("head.weight",j,min(j+2048,vmax));z=F.linear(y,w)
        lse=torch.logaddexp(lse,z.logsumexp(-1)); keep=(tar>=j)&(tar<j+len(w))
        good[keep]=z[keep,tar[keep]-j]
    grad=torch.zeros_like(y)
    for j in range(0,vmax,2048):
        w=m.rows("head.weight",j,min(j+2048,vmax));prob=(F.linear(y,w)-lse[:,None]).exp()
        keep=(tar>=j)&(tar<j+len(w));prob[keep,tar[keep]-j]-=1
        grad.add_(prob@w)
    return grad.view(B,T,C)/T,(lse-good).reshape(B,T).mean(1)


def calibrate(size):
    started=time.perf_counter();m=Weights(size,"source")
    cal=orig.read(OUT/"calibration_windows.json");ids=torch.tensor([w["tokens"] for w in cal])
    B=ids.shape[0]; C=m.width; vals={}
    def gates(v,prefix):
        gs={}
        for key in list(v):
            n=prefix+key
            if n not in m.eligible:continue
            g=torch.zeros((B,1,1),requires_grad=True)
            # Loss derivative along quantize direction at the dense source.
            delta=m.raw(n).to(torch.bfloat16).float().reshape(C)-v[key].reshape(C)
            v[key]=v[key].reshape(1,1,C)+g*delta.view(1,1,C);gs[n]=g
        return gs
    def collect(gs):
        for n,g in gs.items():
            val=(g.grad if g.grad is not None else torch.zeros_like(g)).detach().reshape(B).tolist()
            if not all(map(math.isfinite,val)) or n in vals:raise ValueError("Bad gradient "+n)
            vals[n]=val
    x0=m.embed(ids[:,:-1]); ns=["weight","bias"]
    vn={s:m.weight(s) for s in ["blocks.0.ln0."+tail for tail in ns]}
    ln0=gates(vn,""); init=norm(x0,vn,"blocks.0.ln0");x=init.detach()
    xs=[];vfirst=None
    with torch.no_grad():
        for i in range(m.layers):
            xs.append(x);x,vfirst=block(x,m.block(i),vfirst)
    assert vfirst is not None
    last=x.detach().requires_grad_(True);v={n:m.weight(n) for n in ("ln_out.weight","ln_out.bias")}
    gs=gates(v,"");h=norm(last,v,"ln_out")[:,15:];dh,loss=head_gradient(m,h,ids[:,16:]);h.backward(dh);collect(gs)
    dx=last.grad.detach();dv=torch.zeros_like(vfirst)
    for i in reversed(range(m.layers)):
        xin=xs[i].detach().requires_grad_(True);v=m.block(i);gs=gates(v,f"blocks.{i}.")
        if i:
            vf=vfirst.detach().requires_grad_(True);y,_=block(xin,v,vf);y.backward(dx);dv+=vf.grad.detach()
        else:
            y,vf=block(xin,v,None);torch.autograd.backward([y,vf],[dx,dv])
        dx=xin.grad.detach();collect(gs);del y,vf,v,xin,gs
    init.backward(dx);collect(ln0)
    if set(vals)!=set(m.eligible):raise ValueError("Missing eligible gates")
    k=len(orig.read(orig.OUT/"protocol.json")["packs"][size]["norm"]["dense_names"])
    scores={n:math.fsum(d*d for d in a)/len(a) for n,a in vals.items()}
    selected=sorted(sorted(scores,key=lambda n:(-scores[n],n))[:k]); m.close()
    write(OUT/f"{size}_selection.json",dict(protocol_sha256=orig.sha(OUT/"protocol.json"),checkpoint=size,
        selected=selected,eligible=len(vals),scores=scores,per_window_derivatives=vals,
        source_mean_nll_by_window=loss.tolist(),elapsed_seconds=time.perf_counter()-started,completed_utc=NOW()))
    print(size,"selected",k,"of",len(vals),flush=True)


def pack(size):
    s=orig.read(OUT/f"{size}_selection.json")
    if s["protocol_sha256"]!=orig.sha(OUT/"protocol.json"):raise ValueError("selection protocol")
    m=Weights(size,"source"); picks=set(s["selected"]);dest=location(size,"calibrated")
    dest.mkdir(parents=True,exist_ok=True)
    src=location(size,"uniform"); old=orig.read(src/"manifest.json"); d=orig.read(src/"manifest.json"); offs=0
    if old["meta"]["sector_bytes"]!=0:raise ValueError("unsupported layout")
    with (dest/"weights.bin").open("xb") as f:
        for row in d["tensors"]:
            n=row["name"]; entry=m.e[n];a=row["alignment"]
            if row["name"] in picks:
                t=m.sd[n].contiguous()
                if t.dtype!=torch.bfloat16:raise ValueError(n)
                data=t.view(torch.uint16).numpy().tobytes();row["dequant"]="none"
            else:
                m.f.seek(entry["offset"]);data=m.f.read(entry["length"])
            pad=(-offs)%a;f.write(bytes(pad));offs+=pad
            row.update(offset=offs,length=len(data));f.write(data);offs+=len(data)
    ref=orig.read(orig.OUT/"protocol.json")["packs"][size]["norm"]
    if sum(t["length"] for t in d["tensors"])!=ref["record_bytes"] or offs!=ref["payload_bytes"]:
        raise ValueError("Matched budget invariant failed")
    d["meta"].update(total_bytes=offs,weights_sha256=orig.sha(dest/"weights.bin"),
                     codec_map={n:"none" for n in sorted(picks)})
    orig.write(dest/"manifest.json",d);shutil.copyfile(src/"meta.json",dest/"meta.json")
    # Reread the generated records; unchanged tensors must match the actual
    # uniform bytes, selected tensors must equal source BF16, not just lengths.
    with (dest/"weights.bin").open("rb") as f:
        for e in d["tensors"]:
            n=e["name"]; f.seek(e["offset"]); got=hashlib.sha256(f.read(e["length"])).digest()
            if n in picks:gold=m.sd[n].contiguous().view(torch.uint16).numpy().tobytes()
            else:m.f.seek(m.e[n]["offset"]);gold=m.f.read(m.e[n]["length"])
            if got!=hashlib.sha256(gold).digest():raise ValueError("pack byte mismatch: "+n)
    m.close()
    write(OUT/f"{size}_pack.json",dict(files={n:orig.sha(dest/n) for n in ["manifest.json","meta.json","weights.bin"]},
        protocol_sha256=orig.sha(OUT/"protocol.json"),selection_sha256=orig.sha(OUT/f"{size}_selection.json"),
        verified_records=len(d["tensors"]),payload_bytes=offs,record_bytes=ref["record_bytes"]))


def task(size,policy):
    m=Weights(size,policy); pairs=orig.read(OUT/"task_pairs.json")
    seq=[row[side] for row in pairs for side in ("good","bad")]
    # Cache mathematically identical prefix predictions: only differing suffix
    # terms enter the paired margin. We still compute both full sentence sums.
    width=max(map(len,seq)); ids=torch.zeros(len(seq),width,dtype=torch.long)
    target=torch.zeros_like(ids)
    for j,s in enumerate(seq):
        ids[j,1:len(s)]=torch.tensor(s[:-1]);target[j,:len(s)]=torch.tensor(s)
    with torch.inference_mode():
        x=m.embed(ids);v={n:m.weight(n) for n in ("blocks.0.ln0.weight","blocks.0.ln0.bias")}
        x=norm(x,v,"blocks.0.ln0");first=torch.empty_like(x)
        for i in range(m.layers):
            v=m.block(i)
            for j in range(0,len(x),8):
                y,vf=block(x[j:j+8],v,None if i==0 else first[j:j+8])
                if i==0:first[j:j+8].copy_(vf)
                x[j:j+8].copy_(y)
            del v
        v={n:m.weight(n) for n in ("ln_out.weight","ln_out.bias")};x=norm(x,v,"ln_out")
        mask=torch.arange(width)[None,:]<torch.tensor(list(map(len,seq)))[:,None]
        y=x[mask];tar=target[mask];vmax=m.e["head.weight"]["shape"][0]
        logsum=torch.full((len(y),),-torch.inf);good=torch.zeros_like(logsum)
        for k in range(0,vmax,1024):
            w=m.rows("head.weight",k,min(k+1024,vmax));z=F.linear(y,w)
            logsum=torch.logaddexp(logsum,z.logsumexp(-1));keep=(tar>=k)&(tar<k+len(w))
            good[keep]=z[keep,tar[keep]-k]
        scores=torch.zeros_like(ids,dtype=torch.float64);scores[mask]=(good-logsum).double()
        scores=scores.sum(1).view(-1,2).tolist()
    m.close()
    if not all(math.isfinite(z) for pair in scores for z in pair):raise ValueError("nonfinite BLiMP score")
    write(OUT/f"task_{size}_{policy}.json",dict(protocol_sha256=orig.sha(OUT/"protocol.json"),checkpoint=size,
        policy=policy,pairs=[dict(source=r["source"],row=r["row"],good=v[0],bad=v[1]) for r,v in zip(pairs,scores)]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("phase",choices=["select","pack","task"]);ap.add_argument("size",choices=["small","large"]);ap.add_argument("--policy",choices=["source","norm","uniform","calibrated"])
    a=ap.parse_args();torch.set_num_threads(int(os.getenv("CALIBRATION_THREADS","4")));torch.set_num_interop_threads(1)
    if a.phase=="select":calibrate(a.size)
    if a.phase=="pack":pack(a.size)
    if a.phase=="task":task(a.size,a.policy)

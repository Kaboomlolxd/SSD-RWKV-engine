"""Forward-only finite differences for the archived directional derivatives.

This diagnostic neither re-fits nor modifies a mask. It independently perturbs
two disjoint groups of vectors at once, traversing every eligible parameter.
"""
import argparse
import math
from pathlib import Path

from calibrated_data import OUT,orig


def run(size):
    import torch
    import torch.nn.functional as F
    from calibrated_sensitivity import Weights,block,norm,write,protocol
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    design=orig.read(OUT/"gradient_check_design.json")
    if design["script_sha256"]!=orig.sha(Path(__file__)) or design["protocol_sha256"]!=orig.sha(OUT/"protocol.json"):
        raise ValueError("diagnostic design changed")
    protocol()
    sel=orig.read(OUT/f"{size}_selection.json")
    model=Weights(size,"source")
    cal=orig.read(OUT/"calibration_windows.json")
    tok=torch.tensor([r["tokens"] for r in cal])
    normal=set(orig.read(orig.OUT/"protocol.json")["packs"][size]["norm"]["dense_names"])
    eligible=set(model.eligible)
    if not normal < eligible or eligible!=set(sel["per_window_derivatives"]):
        raise ValueError("wrong direction inventory")
    groups={"normalization":normal,"other":eligible-normal}
    cond=[("source",0.)]+[(group,step*sign) for group in groups for step in design["steps"] for sign in (1,-1)]
    def parameters(weights,prefix):
        delta={}
        for key,w in weights.items():
            n=prefix+key
            if n in eligible:
                delta[key]=model.raw(n).to(torch.bfloat16).float().reshape_as(w)-w
        def draw(group,alpha):
            return {k:(w+alpha*delta[k] if alpha and prefix+k in groups[group] else w) for k,w in weights.items()}
        return draw
    with torch.inference_mode():
        inp=model.embed(tok[:,:-1])
        pre=parameters({n:model.weight(n) for n in ("blocks.0.ln0.weight","blocks.0.ln0.bias")},"")
        acts={k:(norm(inp,pre(*k),"blocks.0.ln0"),None) for k in cond}
        for i in range(model.layers):
            draw=parameters(model.block(i),f"blocks.{i}.")
            for k in cond:
                x,vf=acts[k]
                acts[k]=block(x,draw(*k),vf)
            del draw
        post=parameters({n:model.weight(n) for n in ("ln_out.weight","ln_out.bias")},"")
        target=tok[:,16:].flatten()
        hidden={k:norm(acts[k][0],post(*k),"ln_out")[:,15:].reshape(len(target),-1).contiguous() for k in cond}
        del acts
        lse={k:torch.full((len(target),),-torch.inf,dtype=torch.float64) for k in cond}
        chosen={k:torch.zeros_like(lse[k]) for k in cond}
        vocab=model.e["head.weight"]["shape"][0]
        for j in range(0,vocab,2048):
            w=model.rows("head.weight",j,min(j+2048,vocab))
            take=(target>=j)&(target<j+len(w))
            for k in cond:
                z=F.linear(hidden[k],w).double()
                lse[k]=torch.logaddexp(lse[k],z.logsumexp(-1))
                chosen[k][take]=z[take,target[take]-j]
        losses={k:(lse[k]-chosen[k]).view(len(cal),-1).mean(1).tolist() for k in cond}
    model.close()
    base=losses["source",0.]
    deviations={}
    for g,names in groups.items():
        ref=[math.fsum(sel["per_window_derivatives"][n][i] for n in names) for i in range(len(cal))]
        entry={"vectors":len(names),"gradient":ref,"steps":[]}
        for step in design["steps"]:
            pos,neg=losses[g,step],losses[g,-step]
            fd=[(p-m)/(2*step) for p,m in zip(pos,neg)]
            err=[d-r for d,r in zip(fd,ref)]
            entry["steps"].append(dict(step=step,plus_nll=pos,minus_nll=neg,finite_difference=fd,
                max_abs_error=max(map(abs,err)),relative_l2=math.sqrt(math.fsum(e*e for e in err)/math.fsum(r*r for r in ref)),
                same_sign=sum(a*b>0 for a,b in zip(fd,ref))))
        deviations[g]=entry
    record=dict(checkpoint=size,study="exploratory forward-only gradient diagnostic",design_sha256=orig.sha(OUT/"gradient_check_design.json"),
        selection_sha256=orig.sha(OUT/f"{size}_selection.json"),source_nll=base,
        max_difference_from_calibration_forward=max(abs(a-b) for a,b in zip(base,sel["source_mean_nll_by_window"])),groups=deviations)
    path=OUT/f"{size}_gradient_check.json"
    write(path,record)
    print(size,{g:[(q["step"],q["relative_l2"],q["same_sign"]) for q in r["steps"]] for g,r in deviations.items()},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("size",choices=("small","large"));run(ap.parse_args().size)

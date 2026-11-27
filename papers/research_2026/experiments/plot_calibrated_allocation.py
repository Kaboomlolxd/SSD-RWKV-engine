"""Plot every eligible vector in both completed selections; no inference required."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"evidence/2026-11-24-calibrated-allocation"
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()

def main():
    ids={}
    def read(name):
        f=OUT/name;ids[name]=digest(f);return json.loads(f.read_bytes())
    docs={z:read(f"{z}_selection.json") for z in ("small","large")}
    def parse(name,L):
        if name.startswith("ln_out."):return L-1,name
        a=name.split(".",2);return int(a[1]),a[2]
    norms=["ln0.weight","ln0.bias","ln1.weight","ln1.bias","ln2.weight","ln2.bias",
           "att.ln_x.weight","att.ln_x.bias","ln_out.weight","ln_out.bias"]
    controls=sorted({parse(n,32)[1] for n in docs["large"]["scores"]}-set(norms))
    names=norms+controls
    palette=["#ffffff","#e2e6e8","#305f83","#208678"]
    fig,axs=plt.subplots(1,2,figsize=(7.3,3.85),sharey=True,gridspec_kw={"width_ratios":[12,32]})
    for ax,(sz,L,label) in zip(axs,[("small",12,"0.1B"),("large",32,"2.9B")]):
        obj=docs[sz];chosen=set(obj["selected"]);z=np.zeros((len(names),L),dtype=int)
        for n in obj["scores"]:
            i,name=parse(n,L)
            if z[names.index(name),i]:raise ValueError("duplicate slot")
            z[names.index(name),i]=(2 if name in norms else 3) if n in chosen else 1
        if (z>0).sum()!=obj["eligible"] or (z>=2).sum()!=len(chosen):raise ValueError("Incomplete drawing")
        ax.pcolormesh(np.arange(L+1),np.arange(len(names)+1),z,cmap=ListedColormap(palette),
                      norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),edgecolors="white",linewidth=.30,antialiased=True)
        ax.set_ylim(len(names),0);ax.set_xlim(0,L);ax.axhline(len(norms),color="#64676a",lw=.7)
        ax.set_title(f"{label}: {len(chosen)} slots",loc="left",fontsize=10)
        step=2 if L==12 else 4
        ticks=[i for i in range(0,L,step) if L-1-i>=2]+[L-1]
        ax.set_xticks(np.array(ticks)+.5,labels=ticks);ax.set_xlabel("Block index",fontsize=8)
        ax.tick_params(axis="both",length=0,labelsize=7);ax.set_yticks(np.arange(len(names))+.5,labels=names)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.subplots_adjust(left=.155,right=.99,bottom=.17,top=.91,wspace=.06)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(palette[1:],["Eligible, U8","Selected normalization","Selected recurrent"])],
               loc="lower center",bbox_to_anchor=(.56,-.005),ncol=3,frameon=False,fontsize=8)
    dest=ROOT/"figures/calibrated_allocation.pdf"
    fig.savefig(dest,metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    (OUT/"allocation_figure_hashes.txt").write_text(json.dumps({"input_sha256":ids,"figure_sha256":digest(dest)},indent=2)+"\n",encoding="utf-8")
    print(dest,flush=True)

if __name__=="__main__":main()

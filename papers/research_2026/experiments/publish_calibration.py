"""Publish calibrated-study results only after both checkpoints and all task probes exist."""
from pathlib import Path
import statistics
from calibrated_data import orig,OUT

PAPER=OUT.parents[1]/"sources/main_technical_report.md"
SIZE={"small":"0.1B","large":"2.9B"}
POLICIES=("source","uniform","norm","calibrated")
def tex(x):return f"${x:+.5f}$"
def interval(d):
    lo,hi=d["conditional95"];return f"$[{lo:+.5f}, {hi:+.5f}]$"
def words(d):
    lo,hi=d["conditional95"]
    if hi<0:return "lower loss for calibration"
    if lo>0:return "lower loss for normalization"
    return "an unresolved loss difference"

def stability(size,chosen):
    cal=orig.read(OUT/"calibration_windows.json");g=orig.read(OUT/f"{size}_selection.json")
    d=g["per_window_derivatives"];k=len(chosen)
    res={}
    for src in dict.fromkeys(r["source"] for r in cal):
        ids=[j for j,r in enumerate(cal) if r["source"]!=src]
        top=sorted(d,key=lambda n:(-statistics.mean(d[n][j]**2 for j in ids),n))[:k]
        res[src]=len(set(top)&set(chosen))
    return res

def main():
    from calibration_diagnostics import main as extra
    extra()
    from calibrated_review import main as audit
    data={}
    # Force independent raw-record recomputation before placing any headline in the paper.
    for size in SIZE:
        for phase in ("native","task","probe"):audit(size,phase)
        from native_scorecard import scorecard
        scorecard(size)
        data[size]={p:orig.read(OUT/f"{size}_{p}_analysis.json") for p in ("native","task","probe")}
    probes=[];stabs=[];supp=[]
    for size,label in SIZE.items():
        n,t,p=[data[size][k] for k in ("native","task","probe")]
        d=n["calibrated_minus_norm"]["nll"];dk=n["calibrated_minus_norm"]["kl"]
        pp=t["calibrated_minus_norm"]["accuracy"]
        m=t["calibrated_minus_norm"]["margin"]
        supp.append(f"- **{label}:** native NLL(calibrated minus norm) {d['mean']:+.6f} nats/target (95% conditional interval {d['conditional95'][0]:+.6f} to {d['conditional95'][1]:+.6f}); KL change {dk['mean']:+.6f}. BLiMP accuracy difference {pp['mean']*100:+.2f} percentage points ({pp['conditional95'][0]*100:+.2f} to {pp['conditional95'][1]*100:+.2f}); mean sentence preference margin change {m['mean']:+.4f} nats.")
        probe=p["policies"];probes.extend((v["same_preference"],v["max_abs_margin_error"]) for v in probe.values())
        stabs.append(stability(size,orig.read(OUT/f"{size}_selection.json")["selected"]))
    from edit_allocation_article import apply
    apply(PAPER,data,OUT,orig)
    report=("# Calibrated allocation: completed results\n\n"+ "\n".join(supp)+"\n\n"+
        "All comparisons are calibrated minus normalization. Negative NLL favors calibration; positive agreement accuracy or grammar margin favors calibration. The grammar result uses the decoded evaluator and a prespecified native spot check. Conditional intervals are not equivalence tests.\n\n"+
        f"Native and decoded task probes agree on {sum(x for x,_ in probes)} of 32 preferences (maximum absolute margin difference {max(x for _,x in probes):.4f} nats).\n\n"+
        "Exploratory calibration stability: if one calibration file is omitted and the same gradients reranked, the numbers of selected vectors retained (out of 76 or 196) are "+ "; ".join(f"{label}: "+str(r) for label,r in zip(SIZE.values(),stabs))+". These are selection-sensitivity counts, not new native model runs.\n\n"+
        "See [study design and reproduction](README.md), [small native analysis](small_native_analysis.json), [large native analysis](large_native_analysis.json), [small grammar analysis](small_task_analysis.json), and [large grammar analysis](large_task_analysis.json).\n")
    extra_data=orig.read(OUT/"additional_diagnostics.json")
    report+="\nAn exploratory restriction to the "+str(extra_data["equal_token_length_pairs"])+" pairs with equal token counts on both sides gives the following correct counts: "+ "; ".join(f"{SIZE[k]}: "+str(v["equal_length_task"]) for k,v in extra_data["checkpoints"].items())+". The prespecified primary task scores use all 256 pairs.\n"
    report+="\n[Cross-file sensitivity check](CROSSFIT.md) and independent task/probe reviews for [0.1B](small_task_and_probe_review.md) and [2.9B](large_task_and_probe_review.md) give the per-paradigm counts, native margins and finite-benchmark sensitivity.\n"
    path=OUT/"RESULTS.md"
    if path.exists() and path.read_text(encoding="utf-8")!=report:raise ValueError("Existing report differs")
    path.write_bytes(report.encode("utf-8"));print("Published",path,flush=True)

if __name__=="__main__":main()

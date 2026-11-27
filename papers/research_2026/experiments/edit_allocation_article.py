"""Assemble the manuscript's final comparison from audited estimates only."""
import math
from task_agreement_review import results as independent_task_review


def number(x, digits=5):
    return f"{x:+.{digits}f}"


def mathnum(x, digits=5):
    return "$"+number(x,digits)+"$"


def limits(contrast, digits=5):
    return "$["+", ".join(number(x,digits) for x in contrast["conditional95"])+"]$"


def table(caption, label, columns, headers, rows):
    return "\n".join(["```latex",r"\begin{table}[!htbp]",r"\centering\small",
        r"\caption{"+caption+"}",r"\label{tab:"+label+"}",
        r"\begin{tabular}{@{}"+columns+r"@{}}",r"\toprule",headers+r" \\",
        r"\midrule",*[" & ".join(row)+r" \\" for row in rows],r"\bottomrule",
        r"\end{tabular}",r"\end{table}","```"])


def write_section(source, start, end, body):
    if source.count(start)!=1 or source.count(end)!=1:
        raise ValueError("expected one editorial boundary: "+start+" -> "+end)
    head,rest=source.split(start)
    _,tail=rest.split(end)
    return head+start+"\n\n"+body.strip()+"\n\n"+end+tail


def apply(source, data, output, parent):
    """Use the same comparison direction throughout the new native/task section."""
    policies=["source","uniform","norm","calibrated"]
    paper=source.read_text(encoding="utf-8")
    heading="### Does calibration improve predictions at the same byte budget?"
    for tag in ("### Choosing vectors from calibration text","### Which vectors did calibration choose?"):
        if paper.count(tag)!=1:
            raise ValueError("missing methods or allocation figure")
    prose=[]; small_large=[]; accuracy=[]; margins=[]; nll_rows=[]; task_rows=[]; checked=[]; gaps=[]
    original=parent.read(parent.OUT/"analysis.json")["checkpoints"]
    for size,label in (("small","0.1B"),("large","2.9B")):
        n,t,p=[data[size][k] for k in ("native","task","probe")]
        loss=n["calibrated_minus_norm"]["nll"];kl=n["calibrated_minus_norm"]["kl"]
        lo,hi=loss["conditional95"]
        if hi<0:desc="the conditional interval favors calibration"
        elif lo>0:desc="the conditional interval favors normalization"
        else:desc="the conditional interval spans zero"
        sd=[v for v in loss["source_means"].values()]
        small_large.append(mathnum(loss["mean"]))
        accuracy.append([t["policies"][k]["correct"] for k in policies])
        margins.append(t["calibrated_minus_norm"]["margin"])
        counts=[str(x) for x in accuracy[-1]]
        discord=t["discordances"]["calibrated_minus_norm"]
        task_rows.append([label,*counts,f"{discord['only_first']}/{discord['only_second']}"])
        old=original[size]["nll_norm_minus_control_256"]
        nll_rows.append([label,mathnum(old['mean']),limits(old),mathnum(loss['mean']),limits(loss)])
        diff=round(576*n["policies"]["calibrated"]["top1"])-round(576*n["policies"]["norm"]["top1"])
        prose.append(f"At {label}, {desc}. On the perplexity scale the same primary interval corresponds to a change of {100*math.expm1(lo):+.2f}% to {100*math.expm1(hi):+.2f}% on these files. Calibration changes mean KL from the native FP16 reference by {mathnum(kl['mean'])} nats (secondary 95% interval {limits(kl)}), and changes the number of reference top-one matches by {diff:+d} of 576. File-level native loss differences range from {mathnum(min(sd))} to {mathnum(max(sd))} nats per target.")
        for q in p["policies"].values():
            checked.append(q["same_preference"]);gaps.append(q["max_abs_margin_error"])
        # Recalculate each native margin from the original good/bad scores and
        # re-pair it with the full task by policy, row and paradigm.
        report=independent_task_review(size,True)
        path=output/f"{size}_task_and_probe_review.md"
        if path.exists() and path.read_text(encoding="utf-8")!=report:
            raise ValueError("earlier probe review differs")
        path.write_bytes(report.encode("utf-8"))
    native=table("Native next-token loss at 256 context tokens, nats per target. Both comparisons hold record and aligned file bytes fixed. A negative difference favors the first named policy. Intervals resample the same 12 windows within four fixed files.",
        "native-calibration","lrrrr",r"Model & Norm $-$ fixed & 95\% interval & Cal. $-$ norm & 95\% interval",nll_rows)
    task=table("Grammatical sentence preferred, out of 256 pairs. Source uses the original checkpoint and the common FP32 evaluator. The last column counts decisions correct only with calibration / only with normalization.",
        "task-calibration","lrrrrr","Model & Source & Uniform & Norm & Calibrated & Cal./norm only",task_rows)
    gram=[]
    for i,(size,label) in enumerate((("small","0.1B"),("large","2.9B"))):
        t=data[size]["task"]; a=t["calibrated_minus_norm"]["accuracy"];dis=t["discordances"]["calibrated_minus_norm"]
        if not sum(dis.values()):
            part="the allocations made identical decisions on all 256 pairs"
        else:
            al,ah=[100*v for v in a["conditional95"]]
            part=f"the accuracy change is {100*a['mean']:+.2f} percentage points (conditional 95% interval {al:+.2f} to {ah:+.2f})"
        gram.append(f"At {label}, {part}. The change in mean grammatical-minus-ungrammatical sentence score is {mathnum(margins[i]['mean'])} nats, with a paired interval of {limits(margins[i])}.")
    if any(not sum(data[size]["task"]["discordances"]["calibrated_minus_norm"].values()) for size in data):
        gram.append("For a checkpoint with zero observed disagreements, resampling the empirical pairs necessarily gives a zero-width accuracy interval. Under the frozen sampling design, an exploratory exact 95% upper bound still allows 45 disagreements among the 4,000 pairs in these four paradigms. The evidence supplement derives this bound. Neither calculation tests equivalence on other language tasks.")
    probe=f"The native and decoded evaluators agree on {sum(checked)} of 32 checked preferences; the maximum absolute difference in a sentence margin is {max(gaps):.4f} nats. The probe uses one pair per paradigm, policy and model. It checks the two implementations on these inputs only."
    combined=native+"\n\n"+" ".join(prose)+"\n\n### Agreement on English minimal pairs\n\n"+task+"\n\n"+" ".join(gram)+"\n\n"+probe
    if heading not in paper:
        paper=write_section(paper,"### Agreement on English minimal pairs\n","## Discussion and limitations\n",combined)
        paper=paper.replace("### Agreement on English minimal pairs\n",heading+"\n",1)
    else:
        tail="### Shared execution\n" if paper.index(heading+"\n")<paper.index("### Shared execution\n") else "## Discussion and limitations\n"
        paper=write_section(paper,heading+"\n",tail,combined)
    ns=data["small"]["native"]; nl=data["large"]["native"]
    ds=ns["calibrated_minus_norm"]["nll"]; dl=nl["calibrated_minus_norm"]["nll"]
    st=nl["policies"]; reduction=100*(1-st["calibrated"]["state"]/st["norm"]["state"])
    abs_text=(f"Given a fixed high-precision allowance, should a recurrent language model preserve normalization or calibrate the choice of vectors? We compared complete RWKV-7 packs with identical serialized weight sizes. Calibration on separate text kept every attention-normalization scale and bias but moved 25 of 76 slots at 0.1B and 73 of 196 slots at 2.9B to recurrent controls. On 576 matched next-token targets, the 0.1B loss difference was unresolved. At 2.9B, calibration raised observed-token loss by {dl['mean']:.6f} nats per target (conditional 95% interval {limits(dl,6)}), yet reduced mean terminal-state error relative to native FP16 by {reduction:.0f}%. It reduced mean next-token KL divergence from FP16 at both sizes. On 256 English agreement pairs, the two allocations made identical decisions at each checkpoint: {accuracy[0][2]} correct at 0.1B and {accuracy[1][2]} at 2.9B. These results favor a simple normalization rule for observed-token loss on the larger checkpoint and a calibrated rule for source-model fidelity. The checkpoint-specific allocation maps reproduce both evaluated weight files through the public packer.")
    paper=write_section(paper,"## Abstract\n","## Introduction\n",abs_text)
    start=paper.index("## Introduction\n"); stop=paper.index("## Related work\n")
    old=paper[start:stop]
    marker="The main numerical finding is"
    if marker in old:
        old=old[:old.index(marker)].rstrip()+"\n\nA dense control intervention first isolates the cost of quantizing normalization. We then test complete packs against both a fixed alternative and a data-dependent one. The final comparison asks whether a change in numerical fidelity translates into a grammatical decision. Separate CPU deployment measurements explain why a saving in weight bytes alone does not determine process memory or response time.\n\n"
        paper=paper[:start]+old+paper[stop:]
    paper=paper.replace("Next, draw several equal-budget control sets and compare with a quantizer tuned on separate calibration text; evaluate all policies on the same held-out task with an acceptance margin set in advance.","A next precision study should cover several budgets, more diverse tasks and a second architecture, with task-specific acceptance margins set before scoring. The present calibration covers 128 literary targets, and the agreement benchmark samples just four English paradigms.")
    conclusion=(f"The equal-byte comparison gives two different answers to the allocation question. For observed-token loss, normalization has a small advantage at 2.9B; the 0.1B comparison is unresolved. For fidelity to native FP16, calibration reduces mean distribution divergence and terminal-state error at both sizes. The strongest secondary effect is on the larger checkpoint, where mean relative state error falls from {st['norm']['state']:.5f} to {st['calibrated']['state']:.5f}. Neither allocation changes a single grammatical decision relative to the other in the sampled agreement task. A pack designer can therefore choose normalization as a simple default and evaluate calibration when fidelity to the source state or logits is the requirement. The exact-byte result concerns these two checkpoints and one budget per model; the released maps and scores make it possible to examine a different budget or task without confusing file size with accuracy.")
    paper=write_section(paper,"## Conclusion\n","<!-- appendices -->",conclusion)
    # Keep the two native contrasts and the independent grammar result
    # together; the earlier systems/batching study follows them.
    result_start=paper.index("## Results\n")
    share=paper.index("### Shared execution\n",result_start)
    new=paper.index(heading+"\n",result_start)
    discuss=paper.index("## Discussion and limitations\n",result_start)
    if share < new < discuss:
        paper=paper[:share]+paper[new:discuss]+paper[share:new]+paper[discuss:]
    anchor=r"Native header counts & \path{evidence/2026-11-24-native-inventory/}\\"
    row=r"Calibrated allocation and task & \path{evidence/2026-11-24-calibrated-allocation/}\\"
    if row not in paper:
        if anchor not in paper:
            raise ValueError("missing evidence-table anchor")
        paper=paper.replace(anchor,row+"\n"+anchor)
    source.write_bytes(paper.encode("utf-8"))

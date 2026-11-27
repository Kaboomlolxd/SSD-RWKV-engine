"""Review fixed BLiMP decisions from raw scores. Standard library; no model load.

The optional finite-population bound is an exploratory supplement to the
protocol's paired bootstrap, which degenerates if there are zero discordances.
It applies only to the four specific upstream paradigms and this checkpoint.
"""
import argparse
from collections import Counter
from hashlib import sha256
from math import comb, isfinite
from pathlib import Path
import json
import random

PAPER = Path(__file__).resolve().parents[1]
EVIDENCE = PAPER / "evidence/2026-11-24-calibrated-allocation"
TEXT = PAPER.parents[1] / "_local_paper_studies/2026-11-24-calibrated-allocation/text"
POLICIES = ("source", "uniform", "norm", "calibrated")
FAMILIES = ("regular_plural_subject_verb_agreement_1", "determiner_noun_agreement_1",
            "anaphor_number_agreement", "distractor_agreement_relational_noun")
LABELS = ("Plural subject–verb", "Determiner–noun", "Anaphor number", "Distractor noun")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, description):
    if not condition:
        raise ValueError(description)


def upper_if_none(N, n, H):
    """Invert the largest P(missing all d items) using exact integer arithmetic.

    Across equally sized strata with equal samples w/o replacement, that
    probability is maximal at an allocation as equal as possible. Indeed
    p(k+1)/p(k)=(N-k-n)/(N-k) decreases with k. Counting discordances
    requires no independence or exchangeability of the sentences themselves.
    """
    denominator = comb(N, n)**H
    def possible(d):
        k, rem = divmod(d,H)
        if k > N-n:
            return False
        product = comb(N-k,n)**(H-rem)
        if rem:
            product *= comb(N-k-1,n)**rem if N-k-1 >= n else 0
        return 20*product >= denominator
    lo, hi = 0, N*H+1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if possible(mid):
            lo = mid
        else:
            hi = mid
    return lo


def results(size, include_probes=False):
    protocol = read(EVIDENCE/"protocol.json")
    digest = sha256((EVIDENCE/"protocol.json").read_bytes()).hexdigest()
    pairs = read(EVIDENCE/"task_pairs.json")
    require(sha256((EVIDENCE/"task_pairs.json").read_bytes()).hexdigest() == protocol["task_sha256"], "changed task IDs")
    ids = [(x["source"], x["row"]) for x in pairs]
    margins, correct = {}, {}
    for policy in POLICIES:
        record = read(EVIDENCE/f"task_{size}_{policy}.json")
        require((record["protocol_sha256"],record["checkpoint"],record["policy"]) == (digest,size,policy), "run identity")
        require([(r["source"],r["row"]) for r in record["pairs"]] == ids, "pair ordering")
        margins[policy] = [r["good"]-r["bad"] for r in record["pairs"]]
        require(all(map(isfinite,margins[policy])), "nonfinite score")
        correct[policy] = [m>0 for m in margins[policy]]
    by_family, disagreements, probes = [], [], []
    for j,family in enumerate(FAMILIES):
        index = [i for i,(src,_) in enumerate(ids) if src==family]
        require([ids[i][1] for i in index] == sorted(random.Random(2026112421+j).sample(range(1000),64)), "selected rows do not reproduce")
        source = TEXT / (family+".jsonl")
        if source.is_file():
            raw = source.read_bytes()
            require(sha256(raw).hexdigest()==protocol["sources"][family]["sha256"] and len(raw.splitlines())==1000, "upstream corpus changed")
        counts = [sum(correct[p][i] for i in index) for p in POLICIES]
        diff = [i for i in index if correct["calibrated"][i]!=correct["norm"][i]]
        plus = sum(correct["calibrated"][i] for i in diff)
        by_family.append((LABELS[j],counts,plus,len(diff)-plus))
        disagreements.extend(ids[i] for i in diff)
        if include_probes:
            for p in POLICIES:
                pr = read(EVIDENCE/f"probe_{size}_{p}.json")
                require((pr["checkpoint"],pr["policy"],pr["protocol_sha256"])==(size,p,digest) and len(pr["rows"])==4,"native probe header")
                matches = [r for r in pr["rows"] if (r["source"],r["row"])==ids[index[0]]]
                require(len(matches)==1,"wrong native probe target")
                q = matches[0]; a = q["good"]-q["bad"]; b = margins[p][index[0]]
                require(isfinite(a) and a==q["native_margin"] and b==q["decoded_margin"],"probe margins")
                probes.append((LABELS[j],p,ids[index[0]][1],a,b))
    require(len(ids)==256==len(set(ids)) and len(by_family)==4,"task inventory")
    official = read(EVIDENCE/f"{size}_task_analysis.json")
    for p in POLICIES:
        require(sum(correct[p])==official["policies"][p]["correct"],"correct count")
    disc = official["discordances"]["calibrated_minus_norm"]
    require(sum(x[2] for x in by_family)==disc["only_first"] and sum(x[3] for x in by_family)==disc["only_second"],"discordances")
    title = {"small":"0.1B","large":"2.9B"}[size]
    lines = [f"# Agreement decisions on {title}", "",
        "Counts from the four archived decoded-weight runs, 64 fixed pairs per row. The final columns count pairs correct only with calibration or only with normalization.", "",
        "| Paradigm | Source | Uniform U8 | Normalization | Calibration | Cal. only | Norm only |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label,counts,plus,minus in by_family:
        lines.append("| "+" | ".join(map(str,[label,*counts,plus,minus]))+" |")
    lines += ["",f"Paired preference disagreements: {len(disagreements)}/256. " +
              ("Affected original row identifiers: "+", ".join(f"`{s}:{i}`" for s,i in disagreements)+"." if disagreements else
               "The two allocations made the same grammatical choice on every sampled pair; a paired empirical bootstrap can only resample zero changes.")]
    if not disagreements:
        upper = upper_if_none(1000,64,4)
        lines += ["", f"**Exploratory finite-benchmark bound:** with zero observed disagreements, the 95% upper bound is {upper} of the 4,000 available pairs ({100*upper/4000:.3g}%). This bounds the possible absolute accuracy difference as well. It treats the frozen seeded selections as independent uniform samples without replacement, conditional on these four fixed 1,000-pair paradigms and this checkpoint. It says nothing about other paradigms or languages; no equivalence margin was specified.",
            "", "To obtain the bound, for D total disagreeing pairs maximize the chance of missing all of them over their unknown allocation to the four paradigms. That probability is the product of C(1000−d,64)/C(1000,64) across paradigms, maximized by splitting D as evenly as possible because each next disagreement is progressively harder to miss within the same paradigm. The bound is the largest D for which this maximum is at least 0.05. It does not require the 4,000 sentences to be statistically independent."]
    if include_probes:
        lines += ["","## Native probe","","The original evaluator and the decoded-weight evaluator each scored the first sampled pair per paradigm and policy. Positive margins favor the grammatical sentence. Native source uses the resident FP16 artifact; decoded source uses the original BF16 checkpoint in FP32 arithmetic.","",
            "| Paradigm | Policy | Row | Native margin (nats) | Decoded margin (nats) | Same decision |",
            "| --- | --- | ---: | ---: | ---: | --- |"]
        for fam,p,i,a,b in probes:
            lines.append(f"| {fam} | {p} | {i} | {a:+.5f} | {b:+.5f} | {'yes' if (a>0)==(b>0) else 'no'} |")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("small","large"))
    parser.add_argument("--probes",action="store_true")
    args=parser.parse_args()
    out=EVIDENCE/f"{args.size}_task_{'and_probe_' if args.probes else ''}review.md"
    report=results(args.size,args.probes)
    if out.exists() and out.read_text(encoding="utf-8")!=report:
        raise ValueError(f"Archived review differs: {out}")
    out.write_bytes(report.encode("utf-8"))
    print(out)

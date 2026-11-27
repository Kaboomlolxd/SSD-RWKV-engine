"""Synchronize the paper with complete, paired per-checkpoint records.

Writes only the equal-budget results section and the marked sentence of the
abstract. The final pass independently audits the eight-record analysis before
writing. Build the PDF with build.ps1 afterwards. No native workloads are run.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

from report_budget_checkpoint import report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/2026-11-24-matched-budget"
SOURCE = ROOT/"sources/main_technical_report.md"


def cell(doc, metric, col):
    rows = [line.split("|")[1:-1] for line in doc.splitlines() if line.startswith("| " + metric + " |")]
    if len(rows) != 1:
        raise ValueError(metric)
    m = re.fullmatch(r"([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]", rows[0][col].strip())
    if m is None:
        raise ValueError("Unknown metric format")
    return tuple(float(s) for s in m.groups())


def summarize(out, sizes):
    names = {"small":"0.1B", "large":"2.9B"}
    docs = {k:report(out, k) for k in sizes}
    rows = []; nll = []; kl = []; pri = []
    for k, doc in docs.items():
        for j,h in enumerate((32,256),1):
            m,lo,hi = cell(doc, "NLL, nats/target", j)
            l,_,_ = cell(doc, "KL(FP16 to candidate), nats", j)
            rows.append(f"{names[k]} & {h} & ${m:+.5f}$ & ${lo:+.5f}, {hi:+.5f}$ & ${l:+.5f}$ " + r"\\")
            if h==256:
                nll.append(f"${m:+.5f}$ on {names[k]}")
                kl.append(f"${l:+.5f}$ on {names[k]}")
                pri.append((lo,hi))
    body = ("The same 576 target positions enter each condition. Table~\\ref{tab:budget} gives the paired differences. "
            "Negative values favor normalization for both target loss and KL divergence. Only the 256-token NLL comparisons are primary.\n\n")
    body += "\n".join([r"```latex",r"\begin{table}[!htbp]",r"\centering\small",
        r"\caption{Equal-budget packs: normalization minus the fixed non-normalization allocation, in nats per target. The interval for NLL uses paired resampling of windows within the four fixed text files. KL is from resident FP16 to each candidate.}",
        r"\label{tab:budget}",r"\begin{tabular}{@{}lrrrr@{}}",r"\toprule",
        r"Checkpoint & Context & $\Delta$NLL & 95\% interval & $\Delta$KL \\",r"\midrule",*rows,
        r"\bottomrule",r"\end{tabular}",r"\end{table}",r"```"])
    if len(pri)==1:
        interpretation = "This checkpoint's interval includes zero." if pri[0][0]<=0<=pri[0][1] else "The conditional interval excludes zero on this checkpoint."
    elif all(lo<=0<=hi for lo,hi in pri):
        interpretation = "Both primary intervals include zero. Neither checkpoint establishes a reduction in mean target loss or equivalence within a prespecified tolerance."
    else:
        interpretation = "The primary intervals describe uncertainty among windows within these files. They do not establish an acceptable-loss tolerance on unseen tasks."
    body += "\n\n"+interpretation+" At context 256 the secondary mean KL differences are "+" and ".join(kl)+". KL measures the fidelity of the entire next-token distribution; NLL scores only the observed next token. All window-level effects, short-context results, greedy agreement, state errors and paired horizon interactions are in the evidence record."
    if len(pri)==1:
        body += " The 2.9B equal-budget comparison is still running and contributes no estimate to this revision."
    abstract = "At equal weight-file bytes, retaining normalization instead of a fixed set of other vectors changes mean loss (nats per target) by "+" and ".join(nll)+" (256-token context; four new text files)."
    if len(pri)==2:
        for key in ("large",):
            if cell(docs[key],"NLL, nats/target",2)[1] <= 0 <= cell(docs[key],"NLL, nats/target",2)[2]:
                abstract += " The 2.9B conditional interval includes zero."
    return docs, body, abstract


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("small","both"), required=True)
    args = ap.parse_args()
    sizes = ["small"] if args.stage == "small" else ["small","large"]
    if len(sizes)==2:
        subprocess.run([sys.executable, str(Path(__file__).with_name("review_matched_budget.py")), str(OUT)], check=True)
    docs, body, abstract = summarize(OUT,sizes)
    s = SOURCE.read_text(encoding="utf-8")
    # Scope replacements to the known manuscript structure. Fail if a future
    # editorial rewrite changes the anchors. No substitutions elsewhere.
    head, tail = s.split("## Introduction\n",1)
    start, end = "At equal weight-file bytes, ", "A separate component study"
    if start in head:
        head, old = head.split(start,1)
        _, remainder = old.split(end,1)
        head += end + remainder
    if head.count(end)!=1:
        raise ValueError("Abstract anchor changed")
    head = head.replace(end, abstract+" "+end)
    source = head+"## Introduction\n"+tail
    anchor = "Prediction effects must be measured separately."
    if source.count(anchor)!=1 or source.count("### Shared execution\n")!=1:
        raise ValueError("Results section changed")
    before, rest = source.split(anchor)
    prior, after = rest.split("### Shared execution\n",1)
    if prior.strip() and not prior.lstrip().startswith('The same 576 target positions enter each condition.'):
        raise ValueError('Unrecognized manuscript text after result anchor; review before rebuilding')
    if args.stage=='both' and 'The 2.9B equal-budget comparison is still running' in prior:
        _, expected, _ = summarize(OUT, ['small'])
        if prior.strip()!=expected.strip():
            raise ValueError('Checkpoint results paragraph was edited; preserve it and merge manually')
    source = before+anchor+"\n\n"+body+"\n\n### Shared execution\n"+after
    for name, doc in docs.items():
        path=OUT/(name+"_results.md")
        if path.exists() and path.read_text(encoding="utf-8")!=doc:
            raise ValueError("Existing report changed: "+str(path))
        if not path.exists():
            with path.open("x",encoding="utf-8",newline="\n") as f: f.write(doc)
    SOURCE.write_bytes(source.encode("utf-8"))
    print("Updated source and checkpoint reports:", ", ".join(sizes))


if __name__ == "__main__":
    main()

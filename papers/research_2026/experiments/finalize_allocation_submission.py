"""Rebuild the J.UCS reading copy and validate its local review artifact.

Run after the calibrated study's native, task, probe and report audits finish.
Safe to invoke without models; does not perform any scoring or publish online.
"""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from calibrated_data import OUT,WORK,orig

PAPER=OUT.parents[1]
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def replace_once(path,marker,body):
    text=path.read_text(encoding="utf-8")
    if marker in text:
        if body.strip() not in text:
            raise ValueError(f"earlier summary differs in {path}")
        return
    path.write_bytes((text.rstrip()+"\n\n"+body.strip()+"\n").encode("utf-8"))


def finalize():
    build=orig.read(OUT/"manuscript_build.txt")
    if not (OUT/"RESULTS.md").exists() or not (orig.OUT/"manuscript_build_report.txt").exists():
        raise ValueError("a required study or audit is missing")
    if build["pdf_sha256"]!=digest(PAPER/"main_technical_report.pdf") or build["source_sha256"]!=digest(PAPER/"sources/main_technical_report.md"):
        raise ValueError("report changed since experiment build; review it before bundling")
    journal=PAPER/"jucs/precision_allocation.pdf"
    bundle=PAPER/"release/2026-11-24-precision/precision-review.zip"
    receipt=OUT/"journal_build.txt"
    if receipt.is_file():
        archived=orig.read(receipt)
        current={"report_pdf_sha256":build["pdf_sha256"],"journal_pdf_sha256":digest(journal),
                 "journal_source_sha256":digest(journal.with_suffix(".tex")),
                 "journal_editable_sha256":digest(PAPER/"jucs/article.md"),"bundle_sha256":digest(bundle)}
        if not all(archived.get(key)==value for key,value in current.items()):
            raise ValueError("Existing journal artifacts changed; use a new revision for a replacement")
        print("Previously verified journal artifacts still match their receipt.");return
    for size in ("small","large"):
        for phase in ("native","task","probe"):
            subprocess.run([sys.executable,str(Path(__file__).with_name("calibrated_review.py")),size,phase],check=True)
    data=[]; rows=[]
    for size,lab in (("small","0.1B"),("large","2.9B")):
        n=orig.read(OUT/f"{size}_native_analysis.json");t=orig.read(OUT/f"{size}_task_analysis.json")
        c=n["calibrated_minus_norm"]["nll"];lo,hi=c["conditional95"]; nums=t["policies"]
        rows.append(f"| {lab} | {c['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | {nums['calibrated']['correct']}/256 | {nums['norm']['correct']}/256 |")
        data.append(c)
    tag="## Completed calibrated comparison"
    table=("\n\n| Checkpoint | Native NLL, calibrated minus normalization (conditional 95% interval) | Grammar correct, calibrated | Grammar correct, normalization |\n"
           "| --- | ---: | ---: | ---: |\n"+"\n".join(rows))
    for f in ("PRACTICAL_CLAIMS.md","JOURNAL_PLAN.md"):
        replace_once(PAPER/f,tag,tag+table+
          "\n\nBoth choices have the same number of BF16 slots, tensor record bytes and aligned weight-file bytes. Only observed-token NLL at context 256 is the native primary contrast. The grammar task uses a common decoded-weight evaluator with a separately reported native spot check. See the [audited results](evidence/2026-11-24-calibrated-allocation/RESULTS.md).")
    replace_once(PAPER/"README.md",tag,tag+table+"\n\n[Full comparison and independent task/probe checks](evidence/2026-11-24-calibrated-allocation/RESULTS.md).")
    replace_once(OUT/"README.md",tag,tag+"\n\n[Results and paired intervals](RESULTS.md) · [0.1B native scorecard](small_native_report.md) · [2.9B native scorecard](large_native_report.md) · [0.1B task and native probes](small_task_and_probe_review.md) · [2.9B task and native probes](large_task_and_probe_review.md).")
    replace_once(orig.OUT/"README.md","## Final two-checkpoint audit","## Final two-checkpoint audit\n\nBoth checkpoints and all policies completed. See the [2.9B checkpoint report](large_results.md), [paired analysis](analysis.json), [record hashes](evidence_hashes.json) and [independent rebuild audit](manuscript_build_report.txt). The [subsequent calibrated comparison](../2026-11-24-calibrated-allocation/RESULTS.md) tests a different equal-byte competitor.")
    replace_once(PAPER/"REVIEW_AND_BRAINSTORM.md",tag,tag+table+"\n\nThese are the measurements that replace the earlier proposal for a strong allocation comparator and an independent task. They support a scoped RWKV-7 study; noninferiority across tasks, generality across model families and end-to-end gains on a second host remain open.")
    # Use the reviewed cache where available. Author machines can download
    # the identified publisher archive via the ordinary builder instead.
    kit=orig.ROOT/"tmp/jucs-v5-author-kit.zip"
    cmd=[sys.executable,str(PAPER/"jucs/build_article.py")]
    subprocess.run(cmd+(["--kit",str(kit)] if kit.exists() else []),check=True)
    pages=WORK/"jucs-final-pages";pages.mkdir(exist_ok=True)
    subprocess.run(["pdftoppm","-png","-scale-to","1100",str(journal),str(pages/"page")],check=True)
    subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(journal),str(pages/"article.txt")],check=True)
    log=(orig.ROOT/"_local_paper_studies/jucs-build/precision_allocation.log").read_text(encoding="utf-8",errors="replace")
    issues=[l for l in log.splitlines() if re.search(r"Overfull|undefined references|undefined citations|multiply defined|Missing character",l,re.I)]
    if issues:
        raise ValueError("check journal layout:\n"+"\n".join(issues))
    subprocess.run([sys.executable,str(PAPER/"jucs/prepare_review_bundle.py"),"--out",str(bundle)],check=True)
    info=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),report_pdf_sha256=build["pdf_sha256"],
              journal_pdf_sha256=digest(journal),journal_source_sha256=digest(journal.with_suffix(".tex")),journal_editable_sha256=digest(PAPER/"jucs/article.md"),
              journal_rendered_pages=len(list(pages.glob("page-*.png"))),bundle_sha256=digest(bundle),
              bundle_bytes=bundle.stat().st_size,bundle_extracted_and_audited=True,layout_warnings=issues)
    receipt.write_bytes((json.dumps(info,indent=2)+"\n").encode())
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    finalize()

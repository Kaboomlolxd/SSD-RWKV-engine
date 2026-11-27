"""Build a local reproducible review artifact only from a completed allocation study."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
PAPER=HERE.parent
ROOT=PAPER.parents[1]
CAL=PAPER/"evidence/2026-11-24-calibrated-allocation"
BASE=PAPER/"evidence/2026-11-24-matched-budget"
LICENSES=["LICENSE","NOTICE","papers/research_2026/LICENSE-evidence.txt","papers/research_2026/LICENSE-manuscripts.txt"]
EVIDENCE=("2026-10-30","2026-11-24-calibrated-allocation","2026-11-24-matched-budget",
          "2026-11-24-packed-norm","2026-11-24-budget-weight-error")
SCRIPTS=("build_budget_packs","practical_deployment","matched_budget","review_matched_budget",
         "report_budget_checkpoint","calibrated_data","calibrated_sensitivity","calibrated_native",
         "calibrated_review","calibrated_probe","calibration_diagnostics","allocation_crossfit",
         "task_agreement_review","check_allocation_gradients","plot_calibrated_allocation","native_scorecard","replay_allocation_map","calibration_families",
         "packed_norm","budget_weight_error")
digest=lambda raw:hashlib.sha256(raw).hexdigest()


def main(out):
    for path in (CAL/"RESULTS.md",CAL/"manuscript_build.txt",BASE/"manuscript_build_report.txt",
                 CAL/"small_task_and_probe_review.md",CAL/"large_task_and_probe_review.md",HERE/"precision_allocation.pdf"):
        if not path.is_file():raise ValueError("incomplete study or manuscript: "+str(path))
    # Avoid ever distributing a journal PDF whose rendered input predates the full results.
    tex=(HERE/"precision_allocation.tex").read_text(encoding="utf-8")
    if "tab:native-calibration" not in tex or "tab:task-calibration" not in tex:
        raise ValueError("refresh the J.UCS reading copy")
    filenames={ROOT/r for r in LICENSES}
    filenames.update(HERE/n for n in ("precision_allocation.pdf","precision_allocation.tex","article.md","README.md","build_article.py"))
    filenames.update(PAPER/n for n in ("REPRODUCE.md","generate_preprints.py","sources/main_technical_report.md","figures/calibrated_allocation.pdf"))
    filenames.update((PAPER/"experiments"/(n+".py")) for n in SCRIPTS)
    for directory in EVIDENCE:
        filenames.update(path for path in (PAPER/"evidence"/directory).iterdir()
                         if path.is_file() and path.name!="journal_build.txt" and path.suffix in {".json",".txt",".md",".patch",".zip"})
    files={path.relative_to(ROOT).as_posix():path.read_bytes() for path in sorted(filenames)}
    readme="""# Which RWKV-7 vectors deserve extra precision?

Start with papers/research_2026/jucs/precision_allocation.pdf. The main outcomes and comparison directions are in papers/research_2026/evidence/2026-11-24-calibrated-allocation/RESULTS.md. The earlier matched-budget study uses normalization *minus fixed control*; the calibrated study uses *calibration minus normalization*. Read each outcome on its declared evaluator.

Verify the archive and its primary numerical comparisons after extracting to a fresh directory:

    python verify_allocation.py

Python 3.11+ and NumPy are needed for the numerical audit. No model files, network access, GPU, PyTorch or compiler are needed. The audit verifies every packaged digest, the original matched-budget records, all six calibrated summaries against raw records, all task/probe pair identities and the cross-file sensitivity calculation. It works on local scratch copies of the packaged data.

The native reproduction instructions and source-list hashes are in the evidence READMEs. Native reruns also require the identified full engine checkout, model weights, tokenizer and compiled library. This is a recorded-data artifact, not a standalone native runtime. The official J.UCS style and third-party model weights are not distributed. Source and data licenses are scoped separately. Public release and a persistent identifier are separate steps.
"""
    audit='''"""Verify digests, then regenerate numerical comparisons from raw evidence."""
import hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
for name,h in json.loads((root/"SHA256SUMS.json").read_text(encoding="utf-8")).items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
p=Path("papers/research_2026")
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)
    shutil.copytree(root/p,work/p)
    e=work/p/"experiments"
    def run(script,*args):
        subprocess.run([sys.executable,str(e/(script+".py")),*map(str,args)],cwd=work,check=True)
    run("review_matched_budget",work/p/"evidence/2026-11-24-matched-budget")
    for size in ("small","large"):
        for phase in ("native","task","probe"):run("calibrated_review",size,phase)
        run("task_agreement_review",size,"--probes")
    run("allocation_crossfit")
print("Review archive and saved-record comparisons verified.")
'''
    files.update({"START_HERE.md":readme.encode(),"verify_allocation.py":audit.encode()})
    manifest={k:digest(v) for k,v in sorted(files.items())}
    files["SHA256SUMS.json"]=(json.dumps(manifest,indent=2)+"\n").encode()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)/out.name
        with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,raw in sorted(files.items()):
                info=zipfile.ZipInfo(name,(2026,11,24,0,0,0))
                z.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temp) as z:z.extractall(Path(tmp)/"review")
        subprocess.run([sys.executable,str(Path(tmp)/"review/verify_allocation.py")],check=True)
        raw=temp.read_bytes()
        if out.exists() and out.read_bytes()!=raw:
            raise ValueError("existing review package differs; choose a new output")
        out.write_bytes(raw)
    print(out, "bytes",out.stat().st_size,"sha256",digest(raw),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=PAPER/"release/2026-11-24-precision/precision-review.zip")
    main(ap.parse_args().out)

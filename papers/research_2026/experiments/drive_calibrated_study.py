"""One-shot local experiment driver. Skip completed immutable outputs on recovery.

Runs the calibration/allocation and independent decoded task phases first.
Native comparisons start only after the earlier matched-budget analysis exists.
This script never starts a duplicate parent experiment.
"""
import argparse,datetime,json,os,subprocess,sys,time
from pathlib import Path
from calibrated_data import orig,OUT,WORK

HERE=Path(__file__).resolve().parent
LOGS=WORK/"logs"

def run(done,script,*args):
    if done.exists():
        orig.read(done)  # broken final record must not silently skip a stage
        return
    command=[sys.executable,"-u",str(HERE/script),*args]
    stamp=datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log=LOGS/(stamp+"-"+done.stem+".log"); LOGS.mkdir(parents=True,exist_ok=True)
    print(stamp,done.stem,flush=True)
    with log.open("x",encoding="utf-8") as f:
        p=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,cwd=orig.ROOT)
    if p.returncode!=0 or not done.is_file():raise RuntimeError(f"{script} {args} failed: {log}")
    orig.read(done)

def drive(phase):
    if phase in ("all","design"):
        for size in ("small","large"):
            run(OUT/f"{size}_selection.json","calibrated_sensitivity.py","select",size)
            run(OUT/f"{size}_pack.json","calibrated_sensitivity.py","pack",size)
        for size in ("small","large"):
            for policy in ("source","uniform","norm","calibrated"):
                run(OUT/f"task_{size}_{policy}.json","calibrated_sensitivity.py","task",size,"--policy",policy)
            run(OUT/f"{size}_task_analysis.json","calibrated_review.py",size,"task")
    if phase in ("all","native"):
        while not (orig.OUT/"evidence_hashes.json").exists():
            time.sleep(30)
        for size in ("small","large"):
            run(OUT/f"{size}_native.json","calibrated_native.py",size)
            run(OUT/f"{size}_native_analysis.json","calibrated_review.py",size,"native")
            for policy in ("source","uniform","norm","calibrated"):
                run(OUT/f"probe_{size}_{policy}.json","calibrated_probe.py",size,policy)
            run(OUT/f"{size}_probe_analysis.json","calibrated_review.py",size,"probe")
        # Recompute even previously saved analysis; validate raw identities before publishing.
        for size in ("small","large"):
            for section in ("native","task","probe"):
                subprocess.run([sys.executable,str(HERE/"calibrated_review.py"),size,section],check=True,cwd=orig.ROOT)
        subprocess.run([sys.executable,str(HERE/"publish_calibration.py")],check=True,cwd=orig.ROOT)
        subprocess.run(["powershell","-NoProfile","-ExecutionPolicy","Bypass","-File",str(HERE.parent/"build.ps1")],check=True,cwd=orig.ROOT)
        pdf=HERE.parent/"main_technical_report.pdf"
        subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(pdf),str(pdf.with_suffix(".extracted.txt"))],check=True)
        render=WORK/"final_pages";render.mkdir(exist_ok=True)
        subprocess.run(["pdftoppm","-r","90","-png",str(pdf),str(render/"page")],check=True)
        out=OUT/"manuscript_build.txt"
        out.write_text(json.dumps(dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             pdf_sha256=orig.sha(pdf),source_sha256=orig.sha(HERE.parent/"sources/main_technical_report.md"),
             rendered_pages=len(list(render.glob("page-*.png"))),audit="raw identities, native target pairing, calibration derivatives and chosen sets, pack bytes, task pairing/discordances, native probe"),indent=2)+"\n",encoding="utf-8")
        print("Completed calibrated study and manuscript build",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("phase",choices=["all","design","native"]);drive(ap.parse_args().phase)

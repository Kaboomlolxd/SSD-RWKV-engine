"""Resume only missing original packed jobs without modifying the frozen scripts.

Invoke from the root using the recorded environment. Snapshot each completed
window outside the evidence directory so interruptions don't lose completed
expensive windows. The native scoring loop and its reference-index check are
unchanged; replay keeps the original record order and omits complete windows.
"""
import argparse
import builtins
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matched_budget as mb


def score(policy, local):
    size = "large"
    mb.old.controlled_env()
    original_read = mb.read
    windows = original_read(mb.OUT / "windows.json")
    ref = original_read(mb.OUT / "large_fp16.json")
    protocol = mb.sha(mb.OUT / "protocol.json")
    cache = local / policy
    cache.mkdir(parents=True,exist_ok=True)
    prior=[]
    for w in windows:
        file = cache/(w["id"]+".json")
        if not file.exists():
            break
        q=original_read(file)
        if (q["id"],q["policy"],q["protocol_sha256"]) != (w["id"],policy,protocol):
            raise ValueError("Window checkpoint identity mismatch")
        if [row["context"] for row in q["rows"]]!=list(mb.H) or any(row["id"]!=w["id"] or row["target"]!=w["targets"] for row in q["rows"]):
            raise ValueError("Window checkpoint pairing mismatch")
        prior.extend(q["rows"])
    count=len(prior)//2
    for i,row in enumerate(prior):
        if row["reference_sha256"]!=ref["windows"][i]["reference_sha256"]:
            raise ValueError("Reference fingerprint mismatch")
    def read(path):
        # Only these two logical arrays are sliced together. File hash checks
        # continue to operate on the original complete inputs on disk.
        if path==mb.OUT/"windows.json": return windows[count:]
        if path==mb.OUT/"large_fp16.json": return {**ref,"windows":ref["windows"][2*count:]}
        return original_read(path)
    def progress(*args,**kwargs):
        if len(args)==3 and args[:2]==(size,policy):
            rec=inspect.currentframe().f_back.f_locals["rec"]
            dest=cache/(args[2]+".json"); tmp=dest.with_suffix(".partial")
            tmp.write_text(json.dumps(dict(id=args[2],policy=policy,protocol_sha256=protocol,rows=rec["windows"][-2:]),allow_nan=False),encoding="utf-8")
            os.replace(tmp,dest)
        builtins.print(*args,**kwargs)
    def write(path, data):
        data["windows"]=prior+data["windows"]
        if len(data["windows"])!=24: raise ValueError("Incomplete record")
        for i,row in enumerate(data["windows"]):
            if (row["id"],row["context"],row["target"],row["reference_sha256"])!=tuple(ref["windows"][i][k] for k in ("id","context","target","reference_sha256")):
                raise ValueError("Final pairing mismatch")
        mb.old.write_new(path,data)
    mb.read,mb.print,mb.write=read,progress,write
    print("Starting",policy,"after",count,"verified completed windows;",time.strftime("%Y-%m-%dT%H:%M:%S"),flush=True)
    mb.run(mb.OUT,mb.WORK,size,policy)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy",choices=["uniform","control","norm"])
    args=ap.parse_args()
    local=mb.WORK/"recovery"
    if args.policy:
        # Explicit opt-in only, between complete native policies. This allows
        # an independent small follow-up to use the native runner sequentially.
        # It neither changes nor selects any original outcomes.
        interleave=local/"run_calibrated_small_before_control.flag"
        if args.policy=="control" and interleave.exists():
            cal_out=mb.OUT.parent/"2026-11-24-calibrated-allocation"
            if not (cal_out/"small_native.json").exists():
                r=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("calibrated_native.py")),"small"],cwd=mb.ROOT)
                if r.returncode:
                    print("Independent small follow-up did not complete; original study continues.",flush=True)
            if (cal_out/"small_native.json").exists():
                subprocess.run([sys.executable,str(Path(__file__).with_name("calibrated_review.py")),"small","native"],cwd=mb.ROOT,check=True)
        score(args.policy,local)
    else:
        for policy in ("uniform","control","norm"):
            if not (mb.OUT/f"large_{policy}.json").exists():
                subprocess.run([sys.executable,"-u",__file__,"--policy",policy],check=True,cwd=mb.ROOT)
        if not (mb.OUT/"analysis.json").exists(): mb.analyze(mb.OUT)
        subprocess.run(["powershell","-NoProfile","-ExecutionPolicy","Bypass","-File",str(Path(__file__).with_name("finalize_matched_budget.ps1"))],check=True,cwd=mb.ROOT)

"""Independently rebuild the deployed weights with the public packer CLI.

This checks whether a user can start from the source checkpoint and the
exported name map and reproduce the exact bytes produced by the study's
record-copy builder. No inference and no overwrite of an evaluated pack.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from calibrated_data import orig,OUT,WORK


def run(size):
    report=OUT/f"{size}_cli_replay.json"
    if report.exists():
        raise FileExistsError(report)
    verified=orig.read(OUT/f"{size}_pack.json")
    mapfile=OUT/f"{size}_codec_map.json"
    selection=orig.read(OUT/f"{size}_selection.json")
    if orig.read(mapfile)!={k:"none" for k in selection["selected"]}:
        raise ValueError("exported map differs")
    source=orig.checkpoint(size)
    reference=orig.read(OUT/"protocol.json")["reference"][size]["pth_sha256"]
    if orig.sha(source)!=reference:
        raise ValueError("source differs from original checkpoint")
    base=(WORK/"cli-replay").resolve()
    base.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(base).free < verified["payload_bytes"]+3*(1024**3):
        raise RuntimeError("insufficient temporary space and 3 GiB reserve")
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix=size+"-",dir=base) as tmp:
        root=Path(tmp).resolve()
        if root.parent!=base:raise ValueError("temporary directory escaped study folder")
        p=root/"pack"
        args=["-m","rwkv_ssd.tools.pack_runtime","--input",str(source),"--output",str(p),
              "--pack-codec","scale_u8_grouped","--scale-group-size","32","--pack-layout","layer_grouped",
              "--trinity-quality-preset","legacy","--codec-map-json",str(mapfile)]
        subprocess.run([sys.executable,*args],env=env,cwd=orig.ROOT,check=True,
                       stdout=subprocess.DEVNULL)
        h=orig.sha(p/"weights.bin");m=orig.read(p/"manifest.json")
        saved=orig.read(WORK/size/"pack/manifest.json")
        dense=sorted(t["name"] for t in m["tensors"] if t["dequant"]=="none")
        same_rows=m["tensors"]==saved["tensors"]
        q=dict(checkpoint=size,source_sha256=reference,codec_map_sha256=orig.sha(mapfile),
               packer_sha256=orig.sha(orig.ROOT/"rwkv_ssd/tools/pack_runtime.py"),bytes=(p/"weights.bin").stat().st_size,
               cli_weight_sha256=h,study_weight_sha256=verified["files"]["weights.bin"],dense_names_match=dense==selection["selected"],
               complete_tensor_entries_match=same_rows,tensors=len(m["tensors"]),
               cli_manifest_sha256=orig.sha(p/"manifest.json"),study_manifest_sha256=verified["files"]["manifest.json"],
               differing_meta_fields=sorted(k for k in set(m["meta"])|set(saved["meta"]) if m["meta"].get(k)!=saved["meta"].get(k)),
               scope="Weight file and tensor records; JSON provenance fields may differ. No new certificate or inference.")
        orig.write(report,q)
        if h!=verified["files"]["weights.bin"] or q["bytes"]!=verified["payload_bytes"] or not same_rows or dense!=selection["selected"]:
            raise ValueError("production replay differs; inspect "+str(report))
        print(size,"public packer reproduced",q["bytes"],"weight bytes and",q["tensors"],"records",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("size",choices=("small","large"));run(ap.parse_args().size)

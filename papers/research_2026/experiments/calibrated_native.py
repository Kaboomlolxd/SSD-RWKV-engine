"""Native 256-context evaluation of the learned allocation, using the parent's exact targets."""
import argparse,os,time
from pathlib import Path
from calibrated_data import orig,OUT,WORK,NOW


def score(size):
    import torch,numpy as np
    from calibrated_sensitivity import protocol,location,write
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.layer_keys import manifest_block_layers
    p=protocol();orig.old.controlled_env(); torch.set_num_threads(4);torch.set_num_interop_threads(1)
    parent=orig.read(orig.OUT/"protocol.json");ph=orig.sha(OUT/"protocol.json");par=p["parent_protocol_sha256"]
    w=orig.read(orig.OUT/"windows.json")
    if orig.sha(orig.OUT/"windows.json")!=parent["windows_sha256"] or orig.sha(orig.model(size))!=p["reference"][size]["fp16_sha256"] or any(orig.sha(orig.ROOT/n)!=h for n,h in parent["code_sha256"].items()):raise ValueError("Frozen runtime or model changed")
    ref=orig.read(orig.OUT/f"{size}_fp16.json")
    if ref["protocol_sha256"]!=par or len(ref["windows"])!=24:raise ValueError("Reference mismatch")
    pack=location(size,"calibrated");packid=orig.read(OUT/f"{size}_pack.json")
    if packid["protocol_sha256"]!=ph or packid["selection_sha256"]!=orig.sha(OUT/f"{size}_selection.json") or any(orig.sha(pack/n)!=h for n,h in packid["files"].items()):raise ValueError("Changed allocation")
    os.environ["RWKV_ALLOW_UNCERTIFIED_TRINITY"]="1"
    eng=InferenceEngine(EngineConfig(pack_dir=pack,checkpoint_path=str(orig.model(size)),mode="streaming",**orig.CFG))
    eng.load();b=eng.backend
    try:
        if not b._native_layer_streaming_active() or not b._model.supports_native_u8 or Path(b._dll).resolve()!=orig.DLL.resolve():raise ValueError("Execution path")
        args=(eng._get_or_create_streaming_provider(),eng.manifest.by_layer(),manifest_block_layers(eng.manifest),None)
        b._load_layer_global_weights(args[0],args[1])
        probe=[123,456,789,321];b._layer_reset_state(None);z=b._layer_advance_sequence(probe,*args,score_last=3)
        errs=[]
        for j in range(3):
            b._layer_reset_state(None);gold=b._layer_advance_sequence(probe[:j+2],*args)
            errs.append(float(np.abs(z[j]-gold).max()))
        if not all(0<=x<=.005 for x in errs):raise ValueError("Prefix mismatch")
        rows=[]; tmp=WORK/size/"native"
        for i,s in enumerate(w):
            refrow=ref["windows"][2*i+1];tgt=s["targets"]
            if (refrow["id"],refrow["context"],refrow["target"])!=(s["id"],256,tgt):raise ValueError("Ref pairing")
            file=orig.WORK/"reference"/size/f"{s['id']}-256.npz"
            if orig.sha(file)!=refrow["reference_sha256"]:raise ValueError("Ref cache mismatch")
            snap=tmp/(s["id"]+".json")
            if not snap.exists():
                b._layer_reset_state(None);z=b._layer_advance_sequence(s["context"]+tgt[:-1],*args,score_last=len(tgt));state=b._layer_flat_state()
                with np.load(file,allow_pickle=False) as f:r=f["logits"];rs=f["state"]
                lp,rp=orig.logp(z),orig.logp(r)
                if z.shape!=(48,65536) or state.shape!=rs.shape or not np.isfinite(state).all():raise ValueError("Wrong native output")
                row=dict(id=s["id"],source=s["source"],context=256,target=tgt,reference_sha256=orig.sha(file),
                    nll=(-lp[np.arange(48),tgt]).tolist(),kl_ref_to_candidate=(np.exp(rp)*(rp-lp)).sum(1).tolist(),
                    top1=z.argmax(1).tolist(),ref_top1=r.argmax(1).tolist(),state_rel_l2=float(np.linalg.norm(state.astype("f8")-rs)/np.linalg.norm(rs.astype("f8"))))
                write(snap,dict(protocol_sha256=ph,pack_sha256=packid["files"]["weights.bin"],row=row))
            record=orig.read(snap);row=record["row"]
            if record["protocol_sha256"]!=ph or record["pack_sha256"]!=packid["files"]["weights.bin"] or (row["reference_sha256"],row["target"],row["ref_top1"])!=(refrow["reference_sha256"],tgt,refrow["ref_top1"]):raise ValueError("Checkpoint mismatch")
            rows.append(row);print(size,"calibrated",s["id"],flush=True)
        write(OUT/f"{size}_native.json",dict(protocol_sha256=ph,checkpoint=size,policy="calibrated",parent_protocol_sha256=par,
            pack_sha256=packid["files"]["weights.bin"],prefix_replay_max_abs=errs,windows=rows,completed_utc=NOW()))
    finally:eng.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("size",choices=["small","large"]);score(ap.parse_args().size)

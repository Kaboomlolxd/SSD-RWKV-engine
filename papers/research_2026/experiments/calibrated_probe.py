"""Cross-check four task pairs on the native execution path; diagnostic, no timing claim."""
import argparse,os
from pathlib import Path
from calibrated_data import orig,OUT

def probe(size,policy):
    import numpy as np,torch
    from calibrated_sensitivity import protocol,location,write
    from rwkv_ssd.backends.rwkvcpp import RWKVCppBackend
    from rwkv_ssd.runtime.config import EngineConfig
    from rwkv_ssd.runtime.engine import InferenceEngine
    from rwkv_ssd.runtime.layer_keys import manifest_block_layers
    p=protocol();orig.old.controlled_env();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    parent=orig.read(orig.OUT/"protocol.json");eng=None
    if orig.sha(orig.model(size))!=p["reference"][size]["fp16_sha256"] or any(orig.sha(orig.ROOT/n)!=h for n,h in parent["code_sha256"].items()):raise ValueError("Runtime identity")
    if policy=="source":
        b=RWKVCppBackend();b.load(str(orig.model(size)),"cpu fp32","cpu")
    else:
        path=location(size,policy);ids=orig.read(OUT/f"{size}_pack.json")["files"] if policy=="calibrated" else parent["packs"][size][policy]["files"]
        if any(orig.sha(path/n)!=h for n,h in ids.items()):raise ValueError("Pack identity")
        os.environ["RWKV_ALLOW_UNCERTIFIED_TRINITY"]="1"
        eng=InferenceEngine(EngineConfig(pack_dir=path,checkpoint_path=str(orig.model(size)),mode="streaming",**orig.CFG))
        eng.load();b=eng.backend
        if not b._native_layer_streaming_active() or not b._model.supports_native_u8:raise ValueError("native path disabled")
        args=(eng._get_or_create_streaming_provider(),eng.manifest.by_layer(),manifest_block_layers(eng.manifest),None)
        b._load_layer_global_weights(args[0],args[1])
    if Path(b._dll).resolve()!=orig.DLL:raise ValueError("Unexpected DLL")
    try:
        seen=set();measurements=[]
        doc=orig.read(OUT/f"task_{size}_{policy}.json")
        for i,r in enumerate(orig.read(OUT/"task_pairs.json")):
            if r["source"] in seen:continue
            seen.add(r["source"]);row=dict(source=r["source"],row=r["row"])
            for side in ("good","bad"):
                tokens=r[side];inputs=[0]+tokens[:-1]
                if eng:
                    b._layer_reset_state(None);z=b._layer_advance_sequence(inputs,*args,score_last=len(tokens))
                else:
                    st=None;ls=[]
                    for token in inputs:
                        logits,st=b._model.eval(token,st,None,None,use_numpy=True);ls.append(logits.copy())
                    z=np.stack(ls)
                row[side]=float(orig.logp(z)[np.arange(len(tokens)),tokens].sum())
            other=doc["pairs"][i]
            if (other["source"],other["row"])!=(row["source"],row["row"]):raise ValueError("Task row identity")
            row["native_margin"]=row["good"]-row["bad"];row["decoded_margin"]=other["good"]-other["bad"]
            measurements.append(row)
        write(OUT/f"probe_{size}_{policy}.json",dict(protocol_sha256=orig.sha(OUT/"protocol.json"),checkpoint=size,policy=policy,rows=measurements))
    finally:(eng or b).close()

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("size",choices=["small","large"]);ap.add_argument("policy",choices=["source","uniform","calibrated","norm"])
    a=ap.parse_args();probe(a.size,a.policy)

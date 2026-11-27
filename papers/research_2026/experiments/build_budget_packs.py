"""Build independent matched-budget controls for the paper, never replacing an existing pack."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BASE = {"small": "rwkv7-g1d-0.1b-20260129-ctx8192", "large": "rwkv7-g1g-2.9b-20260526-ctx8192"}
WORK = ROOT / "_local_paper_studies/2026-11-24-matched-budget"


def location(work, size, policy):
    if size == "large" and policy in {"norm", "uniform"}:
        return work.parent / "2026-11-24-packed-norm" / {"norm": "preserve_norm", "uniform": "legacy"}[policy]
    return work / size / policy


def selection(state, layers):
    """Fix the non-norm control identities before inference, without inspecting tensor values."""
    norms, placebo = [], []
    for i in range(layers):
        prefix = f"blocks.{i}."
        names = [prefix+n+"."+s for n in (["ln0"] if i==0 else [])+["ln1","ln2","att.ln_x"] for s in ("weight","bias")]
        if i == layers-1:
            names += ["ln_out.weight","ln_out.bias"]
        candidates = [prefix+"att."+n for n in ("x_r","x_w","x_k","x_v","x_a","x_g","k_a","k_k","a0","w0")] + [prefix+"ffn.x_k"]
        chosen = random.Random(2026112407+i).sample(sorted(candidates), len(names))
        for a,b in zip(names, chosen):
            if state[a].numel()!=state[b].numel() or state[a].dtype!=state[b].dtype or state[b].squeeze().ndim!=1:
                raise ValueError(f"Cannot match records: {a} {b}")
        norms += names
        placebo += chosen
    return norms,placebo


def build(work):
    import torch
    from rwkv_ssd.tools.pack_runtime import pack
    torch.set_num_threads(4)
    for size, base in BASE.items():
        source = ROOT / "test_model" / (base+".pth")
        sd = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
        layers = len({n.split(".")[1] for n in sd if n.startswith("blocks.")})
        norm,control = selection(sd,layers)
        del sd
        for policy in ("control","norm","uniform"):
            path = location(work,size,policy)
            if size == "large" and policy != "control":
                if not (path/"manifest.json").is_file():
                    raise ValueError("Rebuild original pack using the packed_norm protocol: "+str(path))
                continue
            if path.exists():
                raise FileExistsError(path)
            pack(source,path,pack_codec="scale_u8_grouped",pack_layout="layer_grouped",scale_group_size=32,
                 trinity_quality_preset="preserve_norm" if policy=="norm" else "legacy",
                 codec_map={n:"none" for n in control} if policy=="control" else None)
        with (work/size/"selection.json").open("x",encoding="utf-8") as f:
            json.dump({"norm":norm,"control":control,"uniform":[]},f,indent=2)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=WORK)
    build(p.parse_args().work.resolve())


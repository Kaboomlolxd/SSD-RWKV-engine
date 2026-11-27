"""Freeze calibration and independent evaluation inputs before selecting any vectors."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, io, json, random, sys, urllib.request, zipfile
import matched_budget as orig

OUT=orig.OUT.parent/"2026-11-24-calibrated-allocation"
WORK=orig.WORK.parent/"2026-11-24-calibrated-allocation"
NOW=lambda: datetime.now(timezone.utc).isoformat()
SHA=lambda b:hashlib.sha256(b).hexdigest()
CAL=["austen-persuasion","carroll-alice","chesterton-brown","bryant-stories"]
BLIMP="3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
TASKS=["regular_plural_subject_verb_agreement_1","determiner_noun_agreement_1",
       "anaphor_number_agreement","distractor_agreement_relational_noun"]
FILES=["calibrated_data.py","calibrated_sensitivity.py","calibrated_native.py","calibrated_review.py","calibrated_probe.py"]


def fetch(url, dest):
    if not dest.exists():
        req=urllib.request.Request(url,headers={"User-Agent":"SSD-RWKV research artifact"})
        with urllib.request.urlopen(req, timeout=40) as f: data=f.read()
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    return dest.read_bytes()


def freeze():
    if (OUT/"protocol.json").exists(): raise FileExistsError("Protocol already exists")
    sys.path.insert(0,str(orig.ROOT/"backends/rwkvcpp_ref/python"))
    from rwkv_cpp.rwkv_world_tokenizer import get_world_tokenizer_v20230424
    _,encode=get_world_tokenizer_v20230424()
    textzip=fetch(orig.GUT,WORK/"text"/"gutenberg.zip")
    cal=[]; sources={}
    with zipfile.ZipFile(io.BytesIO(textzip)) as z:
        for j,base in enumerate(CAL):
            member=f"gutenberg/{base}.txt"; data=z.read(member)
            ids=encode(data.decode("latin-1").replace("\r\n","\n"))
            sources[base]={"url":orig.GUT,"member":member,"sha256":SHA(data)}
            for k in range(2):
                start=len(ids)*(2*k+1)//4
                # Separate consecutive-token windows around 1/4 and 3/4 of each file.
                cal.append(dict(source=base,offset=start,tokens=ids[start:start+32]))
    task=[]; taskids=set()
    for j,base in enumerate(TASKS):
        url=f"https://raw.githubusercontent.com/alexwarstadt/blimp/{BLIMP}/data/{base}.jsonl"
        data=fetch(url,WORK/"text"/(base+".jsonl"))
        sources[base]={"url":url,"sha256":SHA(data)}
        rows=[json.loads(line) for line in data.splitlines()]
        for i in sorted(random.Random(2026112421+j).sample(range(len(rows)),64)):
            row=rows[i]; g=encode(row["sentence_good"]); b=encode(row["sentence_bad"])
            ident=(tuple(g),tuple(b))
            if ident in taskids: raise ValueError("Duplicate BLiMP pair")
            taskids.add(ident)
            task.append(dict(source=base,row=i,good=g,bad=b))
    old=orig.read(orig.OUT/"protocol.json")
    base_sha=orig.sha(orig.OUT/"protocol.json")
    assert base_sha=="cd36f86d8c0900bc11463bab973c7cda54c56ece18f0545d6e70b3dc0801deee"
    assert not {x["sha256"] for x in old["sources"].values()} & {x["sha256"] for x in sources.values()}
    orig.write(OUT/"calibration_windows.json",cal);orig.write(OUT/"task_pairs.json",task)
    orig.write(OUT/"protocol.json",dict(frozen_utc=NOW(),parent_protocol_sha256=base_sha,
        calibration="Eight 32-token snippets, two per separate source. Sum per-snippet mean target NLL over positions 16 through 31 (0-based target indices); compute source-checkpoint first-order directional derivatives along source-to-decoded-g32 perturbations of each eligible BF16 vector. Rank by mean squared per-snippet derivative, tie break by name. Select globally the first K; fixed selection before native/task evaluation. This is a first-order calibration proxy, not a Fisher matrix estimate or RWKVQuant.",
        eligible="All source BF16 tensors with only one nonunit axis of residual width, including normalization and recurrent vectors; no matrix budget. K=76 or 196. Check equal total record and aligned weight bytes. Dense source calibration uses the RWKV-7 equations in FP32; targets stay native for the complete-pack continuation comparison.",
        primary="For each checkpoint separately, on the parent's 12 paired 256-context windows compare NLL(calibrated)-NLL(norm), also KL(FP16||candidate), greedy agreement, state. Prior small norm scores were known; this is a follow-up comparison, not a blind new corpus.",
        task="Independent BLiMP diagnostic: 64 fixed-seed pairs in each of four agreement paradigms. Sum full sentence token log probabilities conditional on a fixed initial token 0 for every sentence (no EOS or length normalization). Strict good>bad; ties incorrect. Use the same decoded FP32 evaluator for native-source reference, uniform-g32, norm-g32, and calibrated-g32 per checkpoint. Reads archived serialized packs; separate numerical path, not a deployment certificate. Report paired accuracy and margin differences, per-paradigm results and discordant counts. Native probe: rescore the first selected pair in each paradigm per model and policy on the real engine, report direction agreement and maximum log-probability margin difference against the decoded path; disclose all disagreements. Do not infer broad task quality or equivalence.",
        intervals="5000 paired within-source draws using numpy default_rng(2026112424), independent samples of indices per fixed stratum; percentile 95%. Per-checkpoint, not pooled across parameters. No equivalence margin.",
        sources=sources,windows_sha256=orig.sha(OUT/"calibration_windows.json"),task_sha256=orig.sha(OUT/"task_pairs.json"),
        reference=old["inputs"],code={n:orig.sha(Path(__file__).with_name(n)) for n in FILES},
        scope="Single host; earlier experiments known; unknown overlap with pretraining. No timing inference."))


if __name__=="__main__":freeze()

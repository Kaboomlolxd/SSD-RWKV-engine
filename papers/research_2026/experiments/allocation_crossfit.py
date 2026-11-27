"""Exploratory, leave-one-file-out check of the selector's own local proxy.

Uses archived derivatives only. No new native packs or loss estimates.
"""
import hashlib
import json
import math
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "evidence"
CAL = P / "2026-11-24-calibrated-allocation"
BASE = P / "2026-11-24-matched-budget"


def main():
    inputs = {}
    def load(path):
        raw = path.read_bytes()
        inputs[path.relative_to(P).as_posix()] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    snippets = load(CAL/"calibration_windows.json")
    original = load(BASE/"protocol.json")["packs"]
    families = list(dict.fromkeys(r["source"] for r in snippets))
    if len(families)!=4 or len(snippets)!=8:
        raise ValueError("unexpected calibration files")
    folds = {}
    rows = []
    for size,label in (("small","0.1B"),("large","2.9B")):
        selected = load(CAL/f"{size}_selection.json")
        full = set(selected["selected"])
        deriv = selected["per_window_derivatives"]
        norm = set(original[size]["norm"]["dense_names"])
        control = set(original[size]["control"]["dense_names"])
        if not norm|control <= set(deriv) or len(norm)!=len(control) or len(norm)!=len(full):
            raise ValueError("incompatible inventories")
        folds[size] = {}
        for file in families:
            keep = [i for i,r in enumerate(snippets) if r["source"]!=file]
            test = [i for i,r in enumerate(snippets) if r["source"]==file]
            if (len(keep),len(test))!=(6,2):
                raise ValueError("unbalanced fold")
            proxy = lambda v,idx: math.fsum(deriv[v][i]**2 for i in idx)/len(idx)
            fit = sorted(deriv,key=lambda v:(-proxy(v,keep),v))[:len(norm)]
            available = {v:proxy(v,test) for v in deriv}
            total = math.fsum(available.values())
            if not total>0:
                raise ValueError("no finite nonzero sensitivity")
            policies = {"control":control,"norm":norm,"fit_without_file":set(fit)}
            retained = {name:math.fsum(available[v] for v in mask)/total for name,mask in policies.items()}
            overlap = len(set(fit) & full)
            folds[size][file] = dict(retained=retained, held_out_total=total,
                                     overlap_with_full=overlap,training_indices=keep,held_out_indices=test)
            rows.append(f"| {label} | {file} | {overlap}/{len(norm)} | " +
                        " | ".join(f"{100*x:.3f}%" for x in retained.values()) + " |")
    result = {"kind":"exploratory local derivative diagnostic; no model predictions or mask changes",
              "input_sha256":inputs,"folds":folds}
    md = ("# Does a mask retain sensitivity on a calibration file it did not see?\n\n"
          "For each fold, rank eligible vectors using six snippets from three files. On the two snippets from the fourth file, compute the fraction of the total squared directional-derivative score contained in each candidate mask. Each mask uses the same number of BF16 slots. Overlap counts refer to the eight-snippet mask that was actually packed.\n\n"
          "| Model | Omitted file | Overlap | Fixed control | All normalization | Fitted on other files |\n"
          "| --- | --- | ---: | ---: | ---: | ---: |\n" + "\n".join(rows) +
          "\n\nThese percentages are fractions of a **local, additive surrogate**, evaluated at the dense source checkpoint. They are not percentages of deployed loss, error removed, or downstream accuracy. The surrogate ignores interactions when matrices and multiple vectors change together. Each fold's learned allocation is evaluated on a different file from those used to rank it, but all files belong to the original calibration set. This diagnostic was added after calibration. It did not alter either frozen mask.\n")
    for path,body in ((CAL/"crossfit_proxy.json",json.dumps(result,indent=2,allow_nan=False)+"\n"),(CAL/"CROSSFIT.md",md)):
        if path.exists() and path.read_text(encoding="utf-8")!=body:
            raise ValueError(f"previous diagnostic differs: {path}")
        path.write_bytes(body.encode("utf-8"))
    print(md)


if __name__=="__main__":
    main()

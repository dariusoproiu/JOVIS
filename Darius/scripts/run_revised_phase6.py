"""Train once and evaluate the existing baseline on the versioned dataset."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import train_phase6_unet_baseline as train
import evaluate_phase6_unet_baseline as evaluate
from revise_observed_corpus import OUT,checksum,rows

def main():
    from revision_geometry_gate import require_geometry_release
    require_geometry_release()
    v=json.loads((OUT/"verification.json").read_text())
    manifest=OUT/"phase5_dataset_manifest.csv"
    if checksum(manifest)!=v["manifest_sha256"] or v["repeatable_shift_flags"]:raise ValueError("QC signoff required")
    folder=OUT/"phase6"
    train.MANIFEST=manifest
    train.NORMALIZATION=OUT/"phase5_train_normalization.json"
    if not (folder/"training_history.json").exists():
        if (folder/"best.pt").exists():raise RuntimeError("partial training run exists; inspect history before retry")
        sys.argv=[__file__,"--batch-size","8","--epochs","10","--base-channels","16","--output-dir",str(folder)]
        train.main()
    evaluate.MANIFEST=manifest
    evaluate.CHECKPOINT=folder/"best.pt"
    evaluate.OUTPUT=folder
    evaluate.METRICS=folder/"test_metrics.json"
    evaluate.PREDICTIONS=folder/"test_predictions.csv"
    evaluate.REPORT=folder/"unet_report.md"
    evaluate.main()
    totals=defaultdict(lambda:np.zeros((2,3)))
    coef=np.array(v["linear_rgb_coefficients"])
    for r in rows(manifest):
        if r["split"]!="test":continue
        with np.load(r["patch_path"]) as z:
            a=z["observed"];valid=z["valid_mask"]>0;roi=z["vortex_mask"]>0
        linear=coef[0]+sum(c*x.astype(float) for c,x in zip(coef[1:],a[1:]))
        for key in ["overall",r["orbit"]]:
            for i,m in enumerate([valid,roi]):
                totals[key][i]+=[m.sum(),np.abs(a[0,m]-v["median_rounded"]).sum(dtype=float),np.abs(a[0,m]-linear[m]).sum()]
    scores={}
    for key,t in totals.items():
        scores[key]={label:dict(median_constant_mae=row[1]/row[0],linear_rgb_mae=row[2]/row[0]) for label,row in zip(["overall","vortex_roi"],t)}
    (folder/"additional_baselines.json").write_text(json.dumps(scores,indent=2))
if __name__=="__main__":main()

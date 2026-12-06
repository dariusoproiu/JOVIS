"""Verify every released mask and report errors on independently hidden methane."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from freeze_phase7_gap_holdouts import unpack
from materialize_phase7_gap_inputs import Predictor, EMPTY, source_inputs
from phase7_geometry import csv_write, json_write, rows
from train_phase7_detector import paired_inputs, scene_records
from train_phase7_methane_gap import inputs_for


def verify_window(data, row):
    raw = source_inputs(data/row["tensor"])
    derived = source_inputs(data/"estimates"/(row["id"]+".npz"))
    source, masks = raw["source_valid_mask"],raw["band_valid_mask"]
    observation = raw["raw_observed"]
    common = raw["joint_valid_mask"]
    if (masks & ~source).any() or not masks[:,common].all() or observation.dtype != np.float32 or not np.isfinite(observation).all() or observation[~source].any():
        raise ValueError(f"{row['id']} failed independent channel validity")
    m = masks[0]
    p = derived["methane_estimated_mask"]
    x = derived["methane_completed"]
    if (m&p).any() or not np.array_equal(x[m],observation[0,m]) or x[~(m|p)].any() or not np.isfinite(x).all():
        raise ValueError(f"{row['id']} altered measured methane or wrote an untracked value")
    distance=derived["methane_estimated_distance_px"]
    if not np.array_equal(distance>0,p) or (distance>12).any():
        raise ValueError(f"{row['id']} includes an estimate beyond the measured context radius")
    if not np.array_equal(raw["candidate_gap_mask"],p):
        raise ValueError(f"{row['id']} has a coverage disagreement")
    if not np.array_equal(p,derived["source_missing_estimated_mask"]|derived["quality_estimated_mask"]):
        raise ValueError(f"{row['id']} has an incomplete estimate provenance mask")


def verify_detectors(data, annotations):
    old = {r["id"]:r for r in scene_records(annotations)}
    for folder in ("detector_natural","detector_hidden_strip"):
        sequence = scene_records(data/folder)
        assert set(old)=={r["id"] for r in sequence}
        for row in sequence:
            ref = old[row["id"]]
            assert ref["objects"]==row["objects"] and ref["pair"]==row["pair"] and ref["split"]==row["split"]
            with np.load(data/folder/row["tensor"]) as new,np.load(annotations/ref["tensor"]) as original:
                assert np.array_equal(new["score_mask"],original["score_mask"])
                mask=new["band_valid_mask"][0]
                made=new["methane_estimated_mask"]
                a=paired_inputs(new,use_stretch=True,use_filled=False)
                b=paired_inputs(new,use_stretch=True,use_filled=True)
                assert np.array_equal(a[:3],b[:3]) and np.array_equal(a[3,mask],b[3,mask])
                assert (a[3,~mask]==0).all() and (b[3,~(mask|made)]==0).all()
                if folder=="detector_hidden_strip":
                    hidden=new["synthetic_gap_mask"]
                    assert not new["observed"][0,hidden].any()
                    assert not (mask&hidden).any() and not (made&~hidden).any()
                    assert not (new["synthetic_scored_target_mask"]&~hidden).any()
    return len(old)


def verification_metrics(data, records, predict, split, output=None):
    by_id={r["id"]:r for r in records}
    with np.load(data/f"holdout_{split}.npz") as masks:
        cases = [(str(i),str(name),unpack(mask),unpack(truth)) for i,name,mask,truth in
                 zip(masks["ids"],masks["families"],masks["masks"],masks["targets"])]
    grouped = defaultdict(list)
    csv_rows = []
    audit_seen=set()
    raw_cache=None
    for i,family,hidden,truth in cases:
        row=by_id[i]
        if i!=raw_cache:
            source=source_inputs(data/row["tensor"])
            raw=source["raw_observed"]
            valid=source["band_valid_mask"]
            raw_cache=i
        if row["orbit"] not in audit_seen:
            fixture=raw.copy()
            fixture[0,hidden]=3900.
            p=inputs_for(raw, valid, hidden)
            q=inputs_for(fixture, valid, hidden)
            if not np.array_equal(p[0],q[0]) or p[1:]!=q[1:]:
                raise ValueError("A model feature depends on a hidden measured value")
            audit_seen.add(row["orbit"])
        _,visible,filled,estimated=predict(raw,valid,hidden,truth)
        if not np.array_equal(truth,estimated):
            raise ValueError("The test truth mask changed during inference")
        error=filled[truth]-raw[0,truth]
        distances=ndi.distance_transform_edt(~visible[0])[truth]
        signed=error.astype(np.float64)
        points=abs(signed)
        grouped["all"].append(points)
        grouped[f"family/{family}"].append(points)
        grouped[f"PJ{row['orbit']}"].append(points)
        for label,samples in (("distance_1_to_3",distances<=3),
                              ("distance_3_to_6",(distances>3)&(distances<=6)),
                              ("distance_6_to_12",distances>6)):
            grouped[label].append(points[samples])
        csv_rows.append(dict(window=i,orbit=row["orbit"],pair=row["pair"],family=family,pixels=len(points),
                             mae=points.mean(),rmse=np.sqrt(np.mean(signed**2)),signed_error=signed.mean()))
    limits={}
    for key,parts in sorted(grouped.items()):
        z=np.concatenate(parts)
        if len(z):
            limits[key]=dict(pixels=len(z),cases=sum(bool(len(p)) for p in parts),mae=float(z.mean()),
                             abs_error_p90=float(np.quantile(z,.90)))
    csv_write((output or data)/f"{split}_case_metrics.csv",csv_rows)
    return dict(cases=len(cases),windows=len({case[0] for case in cases}),metrics=limits,
                leak_check_flybys=sorted(audit_seen))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("annotations",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(5)
    records=scene_records(args.data)
    for row in records:
        verify_window(args.data,row)
    count=verify_detectors(args.data,args.annotations)
    model=Predictor(args.data)
    validation=verification_metrics(args.data,records,model,"validation")
    test=verification_metrics(args.data,records,model,"test")
    old=json.loads((args.data/"gap_test_metrics.json").read_bytes())["test"][model.selection]["all"]["mae"]
    if abs(old-test["metrics"]["all"]["mae"])>0.15:
        raise ValueError(f"Reproduced held-out MAE deviates from recorded metrics ({old} versus {test['metrics']['all']['mae']})")
    result=dict(independent_masks_verified_for_windows=len(records),detector_crops_verified=count,
                validation=validation,test=test,
                error_bands="Empirical error on deliberately hidden observations, not ground truth or confidence for actual holes.")
    json_write(args.data/"quality_verification.json",result)
    print("Validated the release and independently reproduced test MAE",test["metrics"]["all"]["mae"],flush=True)


if __name__=="__main__":
    main()

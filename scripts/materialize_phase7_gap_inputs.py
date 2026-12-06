"""Materialize measured and gap-filled inputs without changing the paired labels."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
from scipy import ndimage as ndi
import torch

from freeze_phase7_gap_holdouts import XX, YY, seed
from phase7_geometry import csv_write, json_write, rows
from train_phase7_detector import scene_records
from select_phase7_gap_model import load_network
from train_phase7_methane_gap import inputs_for, inverse

EMPTY = np.zeros((128,128), dtype=bool)


class Predictor:
    def __init__(self, path):
        self.selection = json.loads((path/"gap_selection.json").read_bytes())["method"]
        self.model = load_network(path,self.selection)

    def __call__(self, raw, original_valid, hidden, requested):
        valid = original_valid.copy()
        inputs, mean, scale = inputs_for(raw, valid, hidden)
        valid[0] &= ~hidden
        eligible = requested & ~valid[0] & valid[1:].all(axis=0)
        eligible &= ndi.distance_transform_edt(~valid[0]) <= 12
        if self.model is not None:
            with torch.inference_mode():
                predicted = self.model(torch.from_numpy(inputs[None]))[0].numpy()
        else:
            predicted = inputs[8 if self.selection == "spatial" else 9]
        values = inverse(predicted,mean,scale).astype(np.float32)
        fill = np.where(valid[0],raw[0],0).astype(np.float32)
        fill[eligible] = values[eligible]
        observed = np.where(valid, raw, 0).astype(np.float32)
        if (eligible & valid[0]).any() or not np.array_equal(fill[valid[0]],raw[0,valid[0]]):
            raise ValueError("The estimated layer overlaps or modified measured methane")
        return observed, valid, fill, eligible


def stress_mask(ident, scope, physical):
    random = np.random.default_rng(seed("detector_geometry_"+ident, 0))
    y, x = np.where(scope & physical.all(axis=0))
    if len(x)<80:
        raise ValueError(f"{ident} lacks enough covered scored pixels")
    for i in range(24):
        index = random.integers(len(x))
        centre = (x[index],y[index])
        theta = random.uniform(0,np.pi)
        width = random.integers(6,14)
        length = random.integers(48,105)
        v = (XX-centre[0])*np.cos(theta)+(YY-centre[1])*np.sin(theta)
        u = -(XX-centre[0])*np.sin(theta)+(YY-centre[1])*np.cos(theta)
        stripe = (abs(u)<width/2)&(abs(v)<length/2)
        share = float(stripe[y,x].mean())
        if .09 <= share <= .42:
            return stripe
    # Fall back to a deterministic short strip through the centre of the review mask.
    centre = float(np.median(x))
    return (abs(XX-centre)<=3)&(abs(YY-float(np.median(y)))<=32)


def estimate_distance(measured, estimated):
    return np.where(estimated, ndi.distance_transform_edt(~measured), 0).astype(np.float16)


def write_detector(folder, row, observed, masks, scope, complete, estimates, trace):
    stem = row["id"]
    asset = f"windows/{stem}.npz"
    np.savez_compressed(folder/asset, observed=observed, band_valid_mask=masks, input_valid_mask=masks.all(axis=0),
                        score_mask=scope, methane_completed=complete, methane_estimated_mask=estimates,
                        methane_estimated_distance_px=estimate_distance(masks[0],estimates), **trace)
    return dict(row,tensor=asset)


def source_inputs(asset):
    with np.load(asset) as item:
        return {key:item[key] for key in item.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("annotation_data",type=Path)
    parser.add_argument("--threads",type=int,default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    dataset = args.data
    rows_main = scene_records(dataset)
    detector = {r["id"]:r for r in scene_records(args.annotation_data)}
    method = Predictor(dataset)
    setups = (dataset/"detector_natural", dataset/"detector_hidden_strip")
    for analysis in (*setups, dataset/"stress_truth", dataset/"estimates", dataset/"real_estimates",
                     dataset/"survey_estimates", dataset/"masked_survey_estimates"):
        analysis.mkdir(exist_ok=True,parents=True)
        if analysis in setups:
            (analysis/"windows").mkdir(exist_ok=True)
    stats = defaultdict(Counter)
    shape_manifests = [[],[]]
    for i,row in enumerate(rows_main):
        data = source_inputs(dataset/row["tensor"])
        raw,valid = data["raw_observed"],data["band_valid_mask"]
        observed,masks,filled,estimates = method(raw,valid,EMPTY,data["candidate_gap_mask"])
        true_gap = estimates & data["source_missing_gap"]
        excluded = estimates & data["quality_gap"]
        if not np.array_equal(true_gap|excluded, estimates):
            raise ValueError("Each estimate needs a source provenance category")
        stitched = np.where(observed[0] > 0,observed[0],0)
        stitched[true_gap] = filled[true_gap]
        np.savez_compressed(dataset/"estimates"/(row["id"]+".npz"),
            methane_completed=filled, methane_estimated_mask=estimates, source_missing_estimated_mask=true_gap,
            quality_estimated_mask=excluded, methane_completed_source_gaps_only=stitched,
            methane_estimated_distance_px=estimate_distance(masks[0],estimates))
        stats[row["split"]].update(estimated_pixels=int(estimates.sum()),source_missing=int(true_gap.sum()),
                                 quality_excluded=int(excluded.sum()),windows_with_estimates=int(estimates.any()))
        ident = row["detector_id"]
        if ident:
            shape = detector[ident]
            scope = data["score_mask"]
            shape_manifests[0].append(write_detector(setups[0],shape,observed,masks,scope,filled,estimates,
                trace=dict(source_missing_estimated_mask=true_gap,quality_estimated_mask=excluded)))
            hide = stress_mask(ident,scope,valid)
            lab = data["target_valid_mask"] & hide & scope
            if not lab.any():
                raise ValueError(f"{ident} artificial gap skipped the scoring area")
            x,v,m,e = method(raw,valid,hide,hide & valid[0])
            if (v[0]&hide).any() or x[0,hide].any() or (e&~hide).any():
                raise ValueError("Artificial target information leaked into the detector tensor")
            shape_manifests[1].append(write_detector(setups[1],shape,x,v,scope,m,e,
                trace=dict(synthetic_gap_mask=hide,synthetic_scored_target_mask=lab)))
            np.savez_compressed(dataset/"stress_truth"/(ident+".npz"),
                                scores=lab, methane_reference=np.where(lab,raw[0],0))
            stats[row["split"]].update(detector_crops=1,synthetic_hidden_scored_pixels=int(lab.sum()),
                detector_natural_fill_pixels_scored=int((scope&estimates).sum()),
                detector_synthetic_filled_scored_pixels=int((scope&e).sum()))
        if i and i%200==0:
            print("Materialized",i,"of",len(rows_main),"source predictions",flush=True)
    for folder, records in zip(setups,shape_manifests):
        if len(records)!=len(detector) or set(detector)!={row["id"] for row in records}:
            raise ValueError("Detector bridge altered the geometry cohort")
        (folder/"manifest.jsonl").write_text("".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n"
            for r in sorted(records,key=lambda item:item["id"])),encoding="utf-8")
    mined = []
    observed_keys = defaultdict(list)
    for origin, predictions in ((dataset,dataset/"real_estimates"), (dataset/"survey",dataset/"survey_estimates"),
                                (dataset/"masked_survey",dataset/"masked_survey_estimates")):
        manifest = origin/"real_manifest.csv"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        for record in rows(manifest):
            x,y = int(record["x"]),int(record["y"])
            near = observed_keys[record["pair"]]
            if any(abs(x-a)<96 and abs(y-b)<96 for a,b in near):
                continue
            near.append((x,y))
            source = origin/record["tensor"]
            result = source_inputs(source)
            if (result["source_missing_gap"] & (result["methane_framelet"]>0)).any():
                raise ValueError("A projected gap overlaps measured framelet provenance")
            _,v,m,e = method(result["raw_observed"],result["band_valid_mask"],EMPTY,result["source_missing_gap"])
            if not np.array_equal(e,result["source_missing_gap"]):
                raise ValueError("A physical gap did not satisfy the model input contract")
            asset = predictions/(record["id"]+".npz")
            np.savez_compressed(asset,methane_completed=m,methane_estimated_mask=e,measured_methane_mask=v[0],
                                methane_estimated_distance_px=estimate_distance(v[0],e))
            mined.append(dict(record,alignment_protocol=record.get("alignment_protocol","complete_bidirectional"),
                tensor=source.relative_to(dataset).as_posix(),
                estimates=asset.relative_to(dataset).as_posix(),true_missing_estimate_pixels=int(e.sum())))
    if not mined:
        raise ValueError("No verified examples containing genuine projected coverage gaps")
    csv_write(dataset/"genuine_gap_examples.csv",mined)
    report = dict(method=method.selection, source_predictions=stats, genuine_projected_examples=len(mined),
                  genuine_projected_pixels=sum(r["true_missing_estimate_pixels"] for r in mined))
    json_write(dataset/"materialized_summary.json",report)
    print(report,flush=True)


if __name__ == "__main__":
    main()

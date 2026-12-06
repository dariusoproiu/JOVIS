"""Identify isolated red-channel dropouts and mask reviewed spots without altering methane targets."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage as ndi

from phase7_geometry import rows, csv_write, json_write
from train_phase7_detector import scene_records


def read_npz(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def red_dropout(values, available):
    # A red-only short defect is distinct from a shadow or physical cloud edge.
    rgb = np.asarray(values[1:],dtype=np.float32)
    full_rgb = available[1:].all(axis=0)
    around = ndi.maximum_filter(~full_rgb, size=5, mode="nearest")
    median = ndi.median_filter(rgb,size=(1,7,7),mode="nearest")
    sufficient = (median > 100).all(axis=0)
    ratios = rgb / np.maximum(median,1)
    neighbors = (np.abs(ratios[1:] - 1) < .21).all(axis=0)
    possible = full_rgb & sufficient & neighbors & (ratios[0] < .54)
    labels, _ = ndi.label(possible,np.ones((3,3),bool))
    accepted = np.zeros_like(full_rgb)
    for label,boxes in enumerate(ndi.find_objects(labels),1):
        block = labels[boxes] == label
        if not (1 <= block.sum() <= 45) or max(block.shape) > 12:
            continue
        peak = ratios[0][boxes][block].min()
        if peak > .36:
            continue
        # A window near valid-band edges still passes if its local median is physical.
        if around[boxes][block].all() and peak > .23:
            continue
        accepted[boxes] |= block
    return accepted


def halo_pixels(raw, valid, artifact):
    rgb = raw[1:].astype(np.float32)
    ratio = rgb[0] / np.maximum((rgb[1]+rgb[2])*.5,1)
    background = ndi.median_filter(ratio,size=7,mode="nearest")
    ring = ndi.binary_dilation(artifact,iterations=3)
    residual = valid[1:].all(axis=0) & ring & (ratio < background*.82)
    connected = ndi.binary_propagation(artifact,mask=(artifact|residual),structure=np.ones((3,3),bool))
    return connected


def inspect_sets(source, previous, destination):
    destination.mkdir(parents=True,exist_ok=False)
    recon = source/"rgb_to_methane"
    gap = source/"gap_data"
    known = defaultdict(list)
    for row in rows(previous):
        known[row["asset"]].append((int(row["x"]),int(row["y"])))
    audited = []
    maxima = {}
    for family, root, manifest, raw_key, score_key in (
        ("rgb_to_methane",recon,rows(recon/"manifest.csv"),"observed","valid_mask"),
        ("gap_data",gap,scene_records(gap),"raw_observed","target_valid_mask"),
        ("detector_natural",gap/"detector_natural",scene_records(gap/"detector_natural"),"observed","score_mask"),
        ("detector_hidden_strip",gap/"detector_hidden_strip",scene_records(gap/"detector_hidden_strip"),"observed","score_mask"),
    ):
        changes = {}
        for row in manifest:
            key=row.get("patch_path",row.get("tensor"))
            archive=read_npz(root/key)
            raw=archive[raw_key]
            ranges=np.array([4000,30000,30000,30000])[:,None,None]
            valid=archive.get("band_valid_mask",(raw>0)&(raw<ranges)&np.isfinite(raw))
            artifact = red_dropout(raw,valid)
            reference = known[key] if family=="rgb_to_methane" else []
            for x,y in reference:
                if not artifact[y,x]:
                    ratios = raw[1] / np.maximum(np.maximum(raw[2],raw[3]),1)
                    compat = (ratios < .56) & valid[1:].all(axis=0)
                    lab,_ = ndi.label(compat,np.ones((3,3),bool))
                    label = lab[y,x]
                    local = lab==label if label else np.zeros_like(artifact)
                    if 1 <= local.sum() <= 45:
                        artifact |= local
                    else:
                        artifact[y,x] = True
            artifact = halo_pixels(raw,valid,artifact)
            score = archive[score_key].astype(bool)
            if artifact.any():
                changes[key]=artifact
                audited.append(dict(family=family,split=row["split"],orbit=row["orbit"],asset=key,
                                    pixels=int(artifact.sum()),scored_pixels=int((artifact&score).sum()),
                                    previous_review_centres=len(reference)))
        maxima[family]=len(changes)
        np.savez_compressed(destination/f"{family}_candidate_masks.npz",**changes)
    csv_write(destination/"chroma_findings.csv",audited,
              fields=("family","split","orbit","asset","pixels","scored_pixels","previous_review_centres"))
    print(maxima,flush=True)
    print("Scored candidate pixels",Counter({k:sum(r["scored_pixels"] for r in audited if r["family"]==k) for k in maxima}),flush=True)


def fix_reconstruction(source, assessed_masks, output, decisions):
    # Apply only confirmed masks. Any changed training supervision requires recalibration.
    output.mkdir(parents=True,exist_ok=False)
    manifest = rows(source/"manifest.csv")
    repaired = []
    sizes = Counter()
    retained = []
    removed = []
    values = np.zeros(4,dtype=np.float64)
    squares = np.zeros(4,dtype=np.float64)
    pixels = 0
    excluded = {r["asset"]: r["reason"] for r in rows(decisions) if r["family"]=="rgb_to_methane" and r["decision"]=="exclude"}
    confirmed = {r["asset"] for r in rows(decisions) if r["family"]=="rgb_to_methane" and r["decision"]=="artifact"}
    with np.load(assessed_masks,allow_pickle=False) as marked:
        for row in manifest:
            key = row["patch_path"]
            if key in excluded:
                removed.append(dict(asset=key,split=row["split"],orbit=row["orbit"],reason=excluded[key]))
                continue
            target=output/key
            target.parent.mkdir(parents=True,exist_ok=True)
            archive=read_npz(source/key)
            observed=archive["observed"]
            scope=archive["valid_mask"].astype(bool)
            if key in confirmed:
                artifact=marked[key]
                if (artifact & scope).any():
                    raise ValueError(f"{key} intersects supervised data and needs a revised exclusion decision")
                observed[1:,artifact]=0
                archive["rgb_artifact_mask"]=artifact
                np.savez_compressed(target,**archive)
                repaired.append(dict(asset=key,split=row["split"],orbit=row["orbit"],masked_rgb_pixels=int(artifact.sum()),
                                     changed_measured_methane_pixels=0))
            else:
                shutil.copyfile(source/key,target)
            if row["split"]=="train":
                band=observed[:,scope].astype(np.float64)
                values+=band.sum(axis=1)
                squares+=np.square(band).sum(axis=1)
                pixels+=band.shape[1]
            sizes[row["split"]]+=1
            retained.append(row)
    csv_write(output/"manifest.csv",retained)
    mean=values/pixels
    std=np.sqrt(np.maximum(0,squares/pixels-mean**2))
    if (std<=0).any():
        raise ValueError("Degenerate training-band normalization")
    json_write(output/"normalization.json",dict(mean=mean.tolist(),std=std.tolist(),fit_split="train",valid_pixels=pixels))
    csv_write(output/"artifact_repairs.csv",repaired,
              fields=("asset","split","orbit","masked_rgb_pixels","changed_measured_methane_pixels"))
    csv_write(output/"visual_quarantine.csv",removed,fields=("asset","split","orbit","reason"))
    json_write(output/"review_status.json",dict(windows=len(retained),counts=dict(sizes),changed=len(repaired),
               excluded=len(removed),training_started=False))
    print("Reconstruction retained",len(retained),"mask repairs",len(repaired),"withheld",len(removed),flush=True)


def fix_gap(source, masks_file, output):
    import torch

    from materialize_phase7_gap_inputs import Predictor, EMPTY, estimate_distance

    shutil.copytree(source,output)
    method=Predictor(output)
    torch.set_num_threads(4)
    indexed={row["tensor"]:row for row in scene_records(output)}
    receipts=[]
    with np.load(masks_file,allow_pickle=False) as fixes:
        for key in fixes.files:
            row=indexed[key]
            if row.get("detector_id"):
                raise ValueError("This associated detector crop requires matched variant rematerialization")
            archive=read_npz(output/key)
            raw=archive["raw_observed"]
            mask=fixes[key]
            if (mask & archive["target_valid_mask"]).any():
                raise ValueError(f"{key} intersects supervised gap truth")
            archive["rgb_artifact_mask"]=mask
            archive["band_valid_mask"][1:,mask]=False
            for field in ("candidate_gap_mask","source_missing_gap","quality_gap"):
                archive[field]&=~mask
            np.savez_compressed(output/key,**archive)
            observed,valid,filled,estimates=method(raw,archive["band_valid_mask"],EMPTY,archive["candidate_gap_mask"])
            true_gap=estimates&archive["source_missing_gap"]
            excluded=estimates&archive["quality_gap"]
            stitched=np.where(observed[0]>0,observed[0],0)
            stitched[true_gap]=filled[true_gap]
            np.savez_compressed(output/"estimates"/(row["id"]+".npz"),methane_completed=filled,
                methane_estimated_mask=estimates,source_missing_estimated_mask=true_gap,quality_estimated_mask=excluded,
                methane_completed_source_gaps_only=stitched,methane_estimated_distance_px=estimate_distance(valid[0],estimates))
            receipts.append(dict(asset=key,split=row["split"],orbit=row["orbit"],masked_rgb_pixels=int(mask.sum()),
                                 changed_measured_methane_pixels=0))
    csv_write(output/"artifact_repairs.csv",receipts)
    print("Gap-filling band masks repaired",len(receipts),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_subparsers(dest="action",required=True)
    scan=action.add_parser("scan")
    scan.add_argument("source",type=Path)
    scan.add_argument("previous",type=Path)
    scan.add_argument("destination",type=Path)
    fix=action.add_parser("apply-rgb-masks")
    fix.add_argument("source",type=Path)
    fix.add_argument("candidate_masks",type=Path)
    fix.add_argument("output",type=Path)
    fix.add_argument("visual_decisions",type=Path)
    gap=action.add_parser("apply-gap-masks")
    gap.add_argument("source",type=Path)
    gap.add_argument("candidate_masks",type=Path)
    gap.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.action=="scan":
        inspect_sets(args.source,args.previous,args.destination)
    elif args.action=="apply-gap-masks":
        fix_gap(args.source,args.candidate_masks,args.output)
    else:
        fix_reconstruction(args.source,args.candidate_masks,args.output,args.visual_decisions)


if __name__=="__main__":
    main()


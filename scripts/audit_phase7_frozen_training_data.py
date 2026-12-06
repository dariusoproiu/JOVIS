"""Audit every released training asset and its supervised region."""
import csv
from collections import Counter, defaultdict
from contextlib import ExitStack
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
import posixpath
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/phase7_sources/training_ready_2026-12-05/final_photo_audit_2026-12-05"
ARCHIVES={
    "main":"JOVIS_TRAINING_DATA_2026-12-05.zip",
    "precision":"JOVIS_PRECISE_ELLIPSE_DATA_2026-12-05.zip",
    "gap":"JOVIS_METHANE_GAP_DATA_2026-12-05.zip",
}
FOLDERS=("rgb_geometry","rgb_shape_quality","rgb_precise_consensus","paired_geometry","paired_precision",
         "gap_data/detector_natural","gap_data/detector_hidden_strip","gap_data")
RANGES=np.array([4000,30000,30000,30000])[:,None,None]


class Release:
    def __init__(self, stack):
        self.zips={k:stack.enter_context(zipfile.ZipFile(ROOT.parent/v)) for k,v in ARCHIVES.items()}
        self.members={n:z for z in self.zips.values() for n in z.namelist()}

    def open(self, path):
        return self.members[path].open(path)

    def read(self, path):
        return self.members[path].read(path)

    def lines(self, path):
        return [json.loads(x) for x in self.read(path).splitlines()]

    def rows(self, path):
        return list(csv.DictReader(StringIO(self.read(path).decode("utf-8-sig"))))

    def image(self, path):
        with Image.open(BytesIO(self.read(path))) as im:
            im.load()
            return np.array(im)

    def tensor(self, path):
        with np.load(BytesIO(self.read(path)),allow_pickle=False) as data:
            return {k:data[k] for k in data.files}


def path(folder, relative):
    return posixpath.normpath(f"{folder}/{relative}")


def region(points, width, height):
    im=Image.new("1",(width,height))
    ImageDraw.Draw(im).polygon([tuple(x) for x in points],fill=1)
    return np.asarray(im,dtype=bool)


def grouped(records):
    sizes=defaultdict(Counter)
    ids=defaultdict(set)
    orbits=defaultdict(set)
    products=defaultdict(set)
    for row in records:
        split=row["split"]
        sizes[split]["scenes"]+=1
        sizes[split]["ellipses"]+=len(row.get("objects",[]))
        orbits[split].add(int(row["orbit"]))
        ids[split].update(o["catalogue_id"] for o in row.get("objects",[]) if o["catalogue_id"] is not None)
        products[split].update(row.get("pair","").split("__") if row.get("pair") else ())
    return dict(splits=dict(sizes), distinct_catalogue_ids=len(set.union(set(),*ids.values())),
                orbits={x:sorted(y) for x,y in orbits.items()}), (ids,orbits,products)


def contour_checks(o, mask):
    result=[]
    p=np.asarray(o["polygon"],dtype=float)
    shape=o["ellipse"]
    center=np.asarray(shape["center_xy"],dtype=float)
    a,b=shape["semiaxes"]
    angle=np.deg2rad(shape["clockwise_degrees"])
    c,s=np.cos(angle),np.sin(angle)
    h,w=mask.shape
    if len(p)<24 or p.shape[1]!=2 or not np.isfinite(p).all() or not all(np.isfinite([*center,a,b,angle])) or not a>=b>0:
        return ["invalid_contour_or_parameters"], 0.
    if (p<0).any() or (p>=np.array([w,h])).any():
        return ["outline_outside_image"], 0.
    coords=(p-center)@np.array([[c,-s],[s,c]])
    errors=abs(np.linalg.norm(coords/np.array([a,b]),axis=1)-1)
    if errors.max()>.035:
        result.append("polygon_does_not_match_ellipse_parameters")
    if np.max(abs(np.asarray(o["box_xyxy"])-np.r_[p.min(axis=0),p.max(axis=0)]))>.2:
        result.append("bounding_box_does_not_cover_ellipse")
    if max(abs(np.sin(2*angle)-shape["orientation_sin2"]),abs(np.cos(2*angle)-shape["orientation_cos2"]))>.002:
        result.append("encoded_angle_does_not_match_ellipse")
    x,y=np.rint(center).astype(int)
    if not (0<=x<w and 0<=y<h and mask[y,x]):
        result.append("ellipse_center_outside_scoring_mask")
    body=region(p,w,h)
    coverage=float(mask[body].mean()) if body.any() else 0.
    if coverage<.945:
        result.append("insufficient_ellipse_area_support")
    return result,coverage


def cohort(archive, folder, issues, shapes):
    manifest=archive.lines(f"{folder}/manifest.jsonl")
    info, groups=grouped(manifest)
    if len({r["id"] for r in manifest})!=len(manifest):
        issues.append((folder,"*","duplicate_id"))
    for sets in groups:
        for i,k in enumerate(sets):
            for other in list(sets)[i+1:]:
                if sets[k]&sets[other]:
                    issues.append((folder,"*",f"split_overlap:{k}:{other}:{len(sets[k]&sets[other])}"))
    if shapes:
        for split in ("train","validation","test"):
            archive_file=f"{folder}/instances_{split}.json"
            if archive_file not in archive.members:
                continue
            reference=json.loads(archive.read(archive_file))
            these={str(r["id"]):r for r in manifest if r["split"]==split}
            image_ids={i["id"]:i for i in reference["images"]}
            if set(str(i["jovis_id"]) for i in image_ids.values())!=set(these):
                issues.append((folder,split,"coco_different_images"))
            matches=Counter()
            for item in reference["annotations"]:
                row=image_ids[item["image_id"]]
                key=str(row["jovis_id"])
                j=matches[key]
                matches[key]+=1
                if j>=len(these[key]["objects"]):
                    issues.append((folder,key,"coco_extra_annotation"))
                    continue
                truth=these[key]["objects"][j]
                if not np.allclose(np.asarray(item["segmentation"][0]),np.asarray(truth["polygon"]).ravel(),atol=1e-6):
                    issues.append((folder,key,"coco_polygon_difference"))
            if any(matches[key]!=len(r["objects"]) for key,r in these.items()):
                issues.append((folder,split,"coco_counts_differ"))
            for entry in image_ids.values():
                if path(folder,entry["file_name"]) not in archive.members:
                    issues.append((folder,str(entry["jovis_id"]),"coco_image_path_missing"))
                name=entry.get("score_mask")
                if name and name!="score_mask" and path(folder,name) not in archive.members:
                    issues.append((folder,str(entry["jovis_id"]),"coco_mask_path_missing"))
    return manifest,info


def main():
    summary_dir=OUT/"structural"
    summary_dir.mkdir(exist_ok=True,parents=True)
    issues=[]
    summaries={}
    outlines=[]
    photo_flags=[]
    pixel_hashes={}
    gap_masks={}
    precision={}
    with ExitStack() as stack:
        z=Release(stack)
        for folder in FOLDERS:
            manifests,info=cohort(z,folder,issues,folder!="gap_data")
            checks=Counter()
            for i,r in enumerate(manifests):
                ident=str(r["id"])
                try:
                    if "image" in r:
                        im_path=path(folder,r["image"])
                        mask=z.image(path(folder,r["score_mask"])).astype(bool)
                        h,w=r["height"],r["width"]
                        if folder=="rgb_geometry":
                            im=z.image(im_path)
                            if im.shape not in ((h,w,3),(h,w,4)) or im.dtype!=np.uint8:
                                issues.append((folder,ident,"invalid_rgb_png"))
                            if im.shape==(h,w,4):
                                if (im[:,:,3][mask]<255).any():
                                    issues.append((folder,ident,"transparent_rgba_pixels_inside_score_mask"))
                                im=im[:,:,:3]
                            imf=im.astype(np.float32)
                            digest=hashlib.sha256(im.tobytes()).hexdigest()
                            old=pixel_hashes.setdefault(digest,(ident,r["split"]))
                            if old[1]!=r["split"]:
                                issues.append((folder,ident,f"same_decoded_rgb_across_splits:{old[0]}"))
                            p=imf[mask]
                            if not len(p):
                                issues.append((folder,ident,"no_scored_image_pixels"))
                            else:
                                gray=p.mean(axis=1)
                                sat=float(((p==0)|(p==255)).any(axis=1).mean())
                                chroma=float(p.std(axis=1).mean())
                                amp=float(gray.std())
                                mean=float(gray.mean())
                                row_diff=abs(np.diff(imf.mean(axis=2),axis=0))
                                col_diff=abs(np.diff(imf.mean(axis=2),axis=1))
                                seam=float(max(np.quantile(row_diff.mean(axis=1),.98),np.quantile(col_diff.mean(axis=0),.98)))
                                photo_flags.append(dict(id=ident,split=r["split"],orbit=r["orbit"],kind=r["kind"],
                                    scored_fraction=float(mask.mean()),chroma=chroma,contrast=amp,brightness=mean,
                                    clipping=sat,strong_line=seam))
                        elif im_path not in z.members:
                            issues.append((folder,ident,"missing_source_image"))
                        if mask.shape!=(h,w):
                            issues.append((folder,ident,"rgb_mask_dimensions"))
                    else:
                        a=z.tensor(path(folder,r["tensor"]))
                        if folder=="gap_data":
                            source=a["source_valid_mask"]; valid=a["band_valid_mask"]; raw=a["raw_observed"]
                            score=a["target_valid_mask"]
                            e=z.tensor(f"gap_data/estimates/{ident}.npz")
                            estimated=e["methane_estimated_mask"]
                            measured=valid[0]
                            filled=e["methane_completed"]
                            if raw.shape!=(4,128,128) or not np.isfinite(raw).all() or raw[~source].any():
                                issues.append((folder,ident,"invalid_source_array"))
                            if (valid&~source).any() or not valid[:,score].all() or (score&~a["alignment_mask"]).any():
                                issues.append((folder,ident,"masks_inconsistent_with_source"))
                            if (estimated&measured).any() or not np.array_equal(filled[measured],raw[0,measured]):
                                issues.append((folder,ident,"estimated_methane_replaced_measurements"))
                            dist=e["methane_estimated_distance_px"]
                            if (dist>12).any() or not np.array_equal(dist>0,estimated):
                                issues.append((folder,ident,"estimated_methane_outside_admission_radius"))
                            if not np.array_equal(a["candidate_gap_mask"],estimated) or not np.array_equal(
                                e["source_missing_estimated_mask"]|e["quality_estimated_mask"],estimated):
                                issues.append((folder,ident,"invalid_estimate_provenance"))
                            if not np.isfinite(filled).all() or filled[~(measured|estimated)].any():
                                issues.append((folder,ident,"unmarked_estimates_or_nonfinite_fill"))
                            gap_masks[ident]=(r["split"],score.copy(),measured.copy())
                            checks["estimate_pixels"]+=int(estimated.sum())
                            continue
                        mask=a["score_mask"].astype(bool)
                        raw=a["observed"]
                        shared=a["input_valid_mask"]
                        if raw.shape!=(4,128,128) or mask.shape!=(128,128) or not np.isfinite(raw).all():
                            issues.append((folder,ident,"invalid_detector_tensor"))
                        if folder=="paired_precision":
                            precision[ident]=(r,mask,shared)
                        if folder.startswith("gap_data/"):
                            old,expected,common=precision[ident]
                            if r["objects"]!=old["objects"] or r["split"]!=old["split"] or not np.array_equal(mask,expected):
                                issues.append((folder,ident,"paired_bridge_changed_labels_split_or_scope"))
                            bands=a["band_valid_mask"]
                            est=a["methane_estimated_mask"]
                            completion=a["methane_completed"]
                            if not np.array_equal(shared,bands.all(0)):
                                issues.append((folder,ident,"joint_mask_differs_from_independent_product"))
                            if (est&bands[0]).any() or not np.array_equal(completion[bands[0]],raw[0,bands[0]]):
                                issues.append((folder,ident,"paired_detector_fill_replaced_measured_methane"))
                            if folder.endswith("hidden_strip"):
                                hidden=a["synthetic_gap_mask"]
                                hscore=a["synthetic_scored_target_mask"]
                                ref=z.tensor(f"gap_data/stress_truth/{ident}.npz")
                                if (bands[0]&hidden).any() or raw[0,hidden].any() or (est&~hidden).any():
                                    issues.append((folder,ident,"hidden_methane_is_visible_to_model"))
                                if not np.array_equal(hscore,ref["scores"]) or (hscore&(~hidden|~mask|~common)).any():
                                    issues.append((folder,ident,"synthetic_test_reference_mask_disagrees"))
                            if (raw[~bands]!=0).any():
                                issues.append((folder,ident,"nonzero_unmeasured_input"))
                            checks["pixels_filled"]+=int(est.sum())
                            checks["pixels_filled_in_scoring_mask"]+=int((est&mask).sum())
                        else:
                            if (mask&~shared).any() or raw[:,~shared].any():
                                issues.append((folder,ident,"detector_scored_unmeasured_pixels"))
                    for o in r.get("objects",[]):
                        problems,cov=contour_checks(o,mask)
                        for problem in problems:
                            issues.append((folder,ident,problem))
                        outlines.append(dict(dataset=folder,id=ident,orbit=r["orbit"],split=r["split"],
                            catalogue_id=o["catalogue_id"],support=cov,
                            aspect=o["ellipse"]["aspect_ratio"],
                            major_radius=o["ellipse"]["semiaxes"][0],
                            minor_radius=o["ellipse"]["semiaxes"][1]))
                except (KeyError,ValueError,OSError) as exc:
                    issues.append((folder,ident,f"asset_error:{exc}"))
                if i and i%4000==0:
                    print(folder,i,"of",len(manifests),flush=True)
            summaries[folder]=dict(info,checks=dict(checks))
            print(folder, "done", len(manifests), "open issues",len(issues),flush=True)

        groups=z.rows("rgb_to_methane/manifest.csv")
        stats,scope=grouped(groups)
        photo_recon=[]
        for sets in scope:
            for i,k in enumerate(sets):
                if any(sets[k]&sets[o] for o in list(sets)[i+1:]):
                    issues.append(("rgb_to_methane",k,"train_validation_test_overlap"))
        for r in groups:
            key=r["patch_path"]
            a=z.tensor("rgb_to_methane/"+key)
            mask=a["valid_mask"].astype(bool)
            roi=a["vortex_mask"].astype(bool)
            raw=a["observed"]
            if raw.shape!=(4,128,128) or mask.shape!=(128,128) or (roi&~mask).any() or mask.sum()<4096:
                issues.append(("rgb_to_methane",key,"bad_reference_shape_or_mask"))
            if ((~np.isfinite(raw)|(raw<=0)|(raw>=RANGES))&mask).any():
                issues.append(("rgb_to_methane",key,"out_of_range_measured_target"))
            physical=((raw[1:]>0)&(raw[1:]<30000)&np.isfinite(raw[1:])).all(0)
            photo_recon.append(dict(id=key,split=r["split"],orbit=r["orbit"],pair=r["pair"],
                measured_fraction=float(mask.mean()),rgb_only_fraction=float((physical&~mask).mean()),
                mean=float(raw[0,mask].mean()),contrast=float(raw[0,mask].std())))
        summaries["rgb_to_methane"]=stats

        holdouts={}
        for split in ("train","validation","test"):
            a=z.tensor(f"gap_data/holdout_{split}.npz")
            checks=Counter()
            for ident,i,t in zip(a["ids"],a["masks"],a["targets"]):
                archived_split,reference,measured=gap_masks[str(ident)]
                mask=np.unpackbits(i).reshape(128,128).astype(bool)
                score=np.unpackbits(t).reshape(128,128).astype(bool)
                if archived_split!=split or (score&(~mask|~reference|~measured)).any():
                    issues.append(("gap_holdouts",str(ident),"invalid_heldout_targets_or_split"))
                if score.sum()<130 or (ndi.distance_transform_edt(~(measured&~mask))[score]>12).any():
                    issues.append(("gap_holdouts",str(ident),"heldout_target_outside_context_limit"))
                checks.update(cases=1,scored_pixels=int(score.sum()))
            holdouts[split]=dict(checks)
        summaries["gap_holdouts"]=holdouts

        for r in z.rows("gap_data/genuine_gap_examples.csv"):
            a=z.tensor("gap_data/"+r["tensor"])
            f=z.tensor("gap_data/"+r["estimates"])
            missing=a["source_missing_gap"]
            if not np.array_equal(missing,f["methane_estimated_mask"]) or (missing&(a["methane_framelet"]>0)).any():
                issues.append(("genuine_gaps",r["id"],"genuine_missing_mask_conflicts_with_framelet"))
            if not np.array_equal(f["methane_completed"][a["band_valid_mask"][0]],a["raw_observed"][0,a["band_valid_mask"][0]]):
                issues.append(("genuine_gaps",r["id"],"confirmed_methane_value_changed"))
    for name,value in (("rgb_photo_statistics.csv",photo_flags),("ellipse_statistical_audit.csv",outlines),
                       ("reconstruction_photo_statistics.csv",photo_recon)):
        with (summary_dir/name).open("w",newline="",encoding="utf-8") as file:
            write=csv.DictWriter(file,fieldnames=list(value[0]))
            write.writeheader()
            write.writerows(value)
    with (summary_dir/"findings.csv").open("w",newline="",encoding="utf-8") as file:
        write=csv.writer(file)
        write.writerow(("dataset","id","finding"))
        write.writerows(issues)
    (summary_dir/"structured_audit.json").write_text(json.dumps(dict(datasets=summaries,structural_findings=len(issues),
         decoded_rgb_images=len(photo_flags),exact_rgb_pixel_digests=len(pixel_hashes),
         ellipse_records_verified=len(outlines)),indent=2),encoding="utf-8")
    print("Audit complete.",len(issues),"findings.",flush=True)


if __name__=="__main__":
    main()

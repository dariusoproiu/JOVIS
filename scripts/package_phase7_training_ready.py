"""Verify and package the RGB, paired and oriented-ellipse training assets."""
from collections import Counter
import hashlib
import json
import posixpath
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from phase7_geometry import ROOT, SOURCES, poly_mask
from train_phase7_detector import scene_records

WORK=SOURCES/"training_ready_2026-12-05"
SETS=(("rgb_geometry","rgb_geometry"),("rgb_shape_quality","rgb_shape_quality"),
      ("paired_geometry_expanded","paired_geometry"))


def audit(base,paired,shared_rgb=False):
    records=scene_records(base)
    seen=set()
    counts=Counter()
    split_orbits={}
    split_instances={}
    split_exposures={}
    assets=set()
    images=[]
    for r in records:
        if r["id"] in seen:
            raise ValueError(f'Duplicate scene {r["id"]}')
        seen.add(r["id"])
        group=r["split"]
        counts[(group,"scenes")]+=1
        counts[(group,"ellipses")]+=len(r["objects"])
        counts[(group,"backgrounds")]+=not r["objects"]
        split_orbits.setdefault(group,set()).add(r["orbit"])
        if paired:
            split_exposures.setdefault(group,set()).update(r["pair"].split("__"))
            assets.add(r["tensor"])
            with np.load(base/r["tensor"]) as bands:
                observed=bands["observed"]
                valid=bands["input_valid_mask"]
                mask=bands["score_mask"]
            if observed.shape!=(4,128,128) or (mask&~valid).any() or observed[:,~valid].any():
                raise ValueError(f'Bad paired input mask for {r["id"]}')
        else:
            width,height=r["width"],r["height"]
            raw=(base/r["image"]).resolve()
            with Image.open(raw) as image:
                if image.size!=(width,height):
                    raise ValueError(f'Incorrect image size for {r["id"]}')
            with Image.open(base/r["score_mask"]) as image:
                mask=np.asarray(image).astype(bool)
            if mask.shape!=(height,width):
                raise ValueError(f'Incorrect RGB mask size for {r["id"]}')
            mask_path=r["score_mask"].replace("\\","/")
            if not mask_path.startswith("../"):
                assets.add(mask_path)
            r["score_mask"]=mask_path
            dest=f"images/{raw.name}"
            if shared_rgb:
                r["image"]=f"../rgb_geometry/{dest}"
            else:
                images.append((raw,dest))
                r["image"]=dest
            split_instances.setdefault(group,set()).update(v["catalogue_id"] for v in r["objects"])
        for obj in r["objects"]:
            ellipse=obj["ellipse"]
            circle=np.asarray(obj["polygon"])
            if not np.isfinite(circle).all() or not (circle>=1).all() or (circle>=np.array(mask.shape[::-1])-1).any():
                raise ValueError(f'Clipped or nonfinite ellipse for {r["id"]}')
            major,minor=ellipse["semiaxes"]
            if not major>=minor>=4 or not 0<=ellipse["clockwise_degrees"]<=180:
                raise ValueError(f'Invalid oriented target for {r["id"]}')
            cx,cy=np.rint(ellipse["center_xy"]).astype(int)
            local=poly_mask(circle,*mask.shape[::-1])
            if not mask[cy,cx] or float(mask[local].mean())<.945:
                raise ValueError(f'Insufficient scored outline coverage in {r["id"]}')
    for groups in (split_orbits,split_exposures,split_instances):
        for i,(name,values) in enumerate(groups.items()):
            for name2,values2 in list(groups.items())[i+1:]:
                if values&values2:
                    raise ValueError(f"Data leakage between {name} and {name2}")
    for split in ("train","validation","test"):
        if not counts[(split,"ellipses")] or not counts[(split,"backgrounds")]:
            raise ValueError(f"{split} missing positives or backgrounds")
        coco=json.loads((base/f"instances_{split}.json").read_bytes())
        if len(coco["annotations"])!=counts[split,"ellipses"] or len(coco["images"])!=counts[split,"scenes"]:
            raise ValueError(f"COCO differs from manifest in {split}")
    print(base.name,dict(counts),flush=True)
    return records,assets,images


def main():
    archive=ROOT.parent/"JOVIS_TRAINING_DATA_2026-12-05.zip"
    pending=archive.with_suffix(".partial")
    with zipfile.ZipFile(pending,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as zipped:
        for folder,dest in SETS:
            base=WORK/folder
            records,assets,images=audit(base,dest=="paired_geometry",dest=="rgb_shape_quality")
            manifest="".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in records)
            zipped.writestr(f"{dest}/manifest.jsonl",manifest)
            for item in sorted(assets):
                zipped.write(base/item,f"{dest}/{item}",compress_type=zipfile.ZIP_STORED)
            for path,name in images:
                zipped.write(path,f"{dest}/{name}",compress_type=zipfile.ZIP_STORED)
            for item in sorted(p for p in base.glob("*") if p.is_file() and p.name!="manifest.jsonl"):
                zipped.write(item,f"{dest}/{item.name}")
            for item in sorted((base/"review").glob("*.png")):
                zipped.write(item,f"{dest}/review/{item.name}")
        for item in ("rgb_ellipse_observations.csv","rgb_unique_catalogue_geometry.csv","paired_manual_geometry.csv",
                      "morphology_summary.json","morphology_crosscheck.json","rgb_catalogue_morphology_crosscheck.csv",
                     "rgb_catalogue_shape_distribution.png","START_HERE.md"):
            zipped.write(WORK/item,item)
        for folder,file in (("paired_atlas","index.csv"),("paired_atlas","manual_outlines.csv"),
                            ("second_atlas","index.csv"),("second_atlas","manual_outlines.csv"),
                            ("later_flyby_atlas","candidates.csv"),("other_flyby_atlas","candidates.csv"),
                            ("landmark_transfers","results.json")):
            zipped.write(WORK/folder/file,f"audit/{folder}/{file}")
        for script in ("train_phase7_detector.py","train_phase7_ellipse_detector.py","phase7_geometry.py"):
            zipped.write(ROOT/"scripts"/script,f"scripts/{script}")
        pretrained=SOURCES/"detector_manual_training"/"rgb_pretrain_run"
        for name in ("best.pt","metrics.json"):
            zipped.write(pretrained/name,f"initialization/{name}")
    with zipfile.ZipFile(pending) as zipped:
        if zipped.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        names=set(zipped.namelist())
        for _,dest in SETS:
            for line in zipped.read(f"{dest}/manifest.jsonl").splitlines():
                row=json.loads(line)
                references=[row["tensor"]] if "tensor" in row else [row["image"],row["score_mask"]]
                if any(posixpath.normpath(f"{dest}/{item}") not in names for item in references):
                    raise ValueError(f'The archive is missing an asset for {row["id"]}')
        print("Verified",len(names),"ZIP files and all manifest paths",flush=True)
    pending.replace(archive)
    with archive.open("rb") as file:
        sha=hashlib.file_digest(file,"sha256").hexdigest()
    archive.with_suffix(".sha256").write_text(f"{sha}  {archive.name}\n",encoding="ascii")
    print(archive,archive.stat().st_size,sha,flush=True)


if __name__=="__main__":
    main()

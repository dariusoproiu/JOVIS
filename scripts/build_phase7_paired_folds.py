"""Export paired vortex folds that hold out complete flybys and source exposures."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from phase7_geometry import SOURCES, json_write
from export_phase7_training_geometry import coco_export
from package_phase7_training_ready import audit
from train_phase7_detector import Scenes, scene_records

FOLDS = (
    ((27,29),31),
    ((28,33),32),
    ((30,34),31),
    ((31,32,36),27),
)


def verify_inputs(base, records):
    unique={}
    dataset_rgb=Scenes(base,records,methane=False,geometry=True,paired_stretch=True)
    dataset_methane=Scenes(base,records,methane=True,geometry=True,paired_stretch=True)
    for i,row in enumerate(records):
        with np.load(base/row["tensor"]) as packaged:
            rgb=np.ascontiguousarray(packaged["observed"][1:])
            measured=np.ascontiguousarray(packaged["observed"][0])
            digest=hashlib.sha256(rgb.tobytes()+measured.tobytes()).hexdigest()
            if digest in unique:
                raise ValueError(f'Exact repeated measured inputs in {row["id"]} and {unique[digest]}')
            unique[digest]=row["id"]
            original_mask=packaged["input_valid_mask"]
            source=row.get("source")
            if source and row.get("provenance",{}).get("source_sha256"):
                path=SOURCES/source
                claimed=row["provenance"]["source_sha256"]
                assert hashlib.sha256(path.read_bytes()).hexdigest()==claimed
                with np.load(path) as original:
                    assert original["valid_mask"][original_mask].all()
                    assert np.array_equal(packaged["observed"][:,original_mask],original["observed"][:,original_mask])
        first=dataset_rgb[i]
        second=dataset_methane[i]
        assert np.array_equal(first[0][:3],second[0][:3])
        assert not first[0][3].any() and second[0][3].any()
        assert all(np.array_equal(a,b) for a,b in zip(first[1:],second[1:]))
        assert int(first[1].eq(1).sum())==len(row["objects"])
    return dict(unique_input_tensors=len(unique),matching_mode_inputs=True,
                raw_measurements_unchanged_under_common_mask=True,all_ellipse_target_cells_present=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    records,_,_=audit(args.base,paired=True)
    results=verify_inputs(args.base,records)
    declared=[orbit for test,_ in FOLDS for orbit in test]
    assert sorted(declared)==sorted({r["orbit"] for r in records})
    args.output.mkdir(exist_ok=False)
    by_fold={}
    pooled=Counter()
    for i,(tested,validation) in enumerate(FOLDS,1):
        name=f"fold_{i}"
        path=args.output/name
        (path/"windows").mkdir(parents=True)
        items=[]
        for r in records:
            orbit=r["orbit"]
            split="test" if orbit in tested else "validation" if orbit==validation else "train"
            item=dict(r,split=split)
            source=args.base/r["tensor"]
            dest=path/r["tensor"]
            try:
                os.link(source,dest)
            except OSError:
                shutil.copy2(source,dest)
            items.append(item)
        with (path/"manifest.jsonl").open("w",encoding="utf-8") as file:
            for r in items:
                file.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        stats={}
        for split in ("train","validation","test"):
            selected=[r for r in items if r["split"]==split]
            json_write(path/f"instances_{split}.json",coco_export(path,selected))
            stats[split]=dict(windows=len(selected),ellipses=sum(len(r["objects"]) for r in selected),
                              backgrounds=sum(not r["objects"] for r in selected),
                              pairs=len({r["pair"] for r in selected}),
                              flybys=sorted({r["orbit"] for r in selected}))
            if split=="test":
                pooled.update(r["id"] for r in selected)
        audit(path,paired=True)
        by_fold[name]=stats
    assert set(pooled)=={r["id"] for r in records} and all(v==1 for v in pooled.values())
    json_write(args.output/"summary.json",dict(protocol="Four grouped folds with one scored test appearance for each window.",
               folds=by_fold,pooled_windows=len(records),pooled_ellipses=sum(len(r["objects"]) for r in records),
               pooled_flybys=sorted(declared),checks=results,training_started=False))


if __name__=="__main__":
    main()


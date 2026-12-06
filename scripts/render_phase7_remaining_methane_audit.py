"""Render remaining methane training and validation photos for the visual audit."""
from contextlib import ExitStack
from pathlib import Path
import csv

import numpy as np

from audit_phase7_frozen_training_data import OUT, Release
import render_phase7_frozen_photo_audit as render


def main():
    render.recorded=[]
    with (OUT/"visual_sample_index.csv").open(newline="",encoding="utf-8") as file:
        existing=list(csv.DictReader(file))
    with ExitStack() as stack:
        z=Release(stack)
        data=z.rows("rgb_to_methane/manifest.csv")
        for r in data:r["id"]=Path(r["patch_path"]).stem
        seen={r["id"] for r in existing if r["dataset"].startswith("rgb_to_methane")}
        remaining=sorted((r for r in data if r["id"] not in seen),
                         key=lambda r:(r["split"],int(r["orbit"]),r["patch_path"]))
        def rgb_card(row):
            a=z.tensor("rgb_to_methane/"+row["patch_path"])
            raw=a["observed"]; mask=a["valid_mask"].astype(bool)
            measured=(raw[1:]>0)&(raw[1:]<30000)&np.isfinite(raw[1:])
            visible=render.visible(raw[1:],measured)
            target,_=render.gray(raw[0],mask)
            return (visible,target),f'{row["split"][:3]} PJ{row["orbit"]} {row["id"][-17:]}'
        render.make_set("rgb_to_methane_remaining",remaining,rgb_card,(95,5,30,2),("RGB input","Methane target"))
        rows=z.lines("gap_data/manifest.jsonl")
        seen={r["id"] for r in existing if r["dataset"] in ("gap_test_all","gap_train_val")}
        remaining=sorted((r for r in rows if r["id"] not in seen),
                         key=lambda r:(r["split"],r["orbit"],r["id"]))
        def gap_card(row):
            a=z.tensor("gap_data/"+row["tensor"])
            e=z.tensor("gap_data/estimates/"+row["id"]+".npz")
            raw=a["raw_observed"]; valid=a["band_valid_mask"]
            rgb=render.visible(raw[1:],valid[1:])
            before,scale=render.gray(raw[0],valid[0])
            mask=e["methane_estimated_mask"]
            after,_=render.gray(e["methane_completed"],valid[0]|mask,scale,mask)
            return (rgb,before,after),f'{row["id"]} PJ{row["orbit"]} {row["split"][:3]}'
        render.make_set("gap_remaining",remaining,gap_card,(88,4,24,3),("Measured RGB","Measured methane","Filled (cyan)"))
    with (OUT/"visual_remaining_index.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=("dataset","sheet","id","split","orbit"))
        w.writeheader();w.writerows(render.recorded)
    print("Rendered",len(render.recorded),"remaining methane photo entries.",flush=True)


if __name__=="__main__":
    main()

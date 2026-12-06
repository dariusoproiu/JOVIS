"""Reproject labelled methane observations and audit the native outputs in isolated staging."""
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/"data/qc_revision_2/label_calibration"
REV1=ROOT/"data/qc_revision_1"

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def record(path,obj):
    temp=path.with_suffix(".working")
    temp.write_text(json.dumps(obj,indent=2),encoding="utf-8")
    os.replace(temp,path)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def clock():return datetime.now(timezone.utc).isoformat()

def project_on_linux(pair):
    import reproject_methane_geometry as repro
    repro.BASE=STAGE/"framelets"
    repro.correct(pair)

def process(pair,rr):
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    from check_wide_alignment import score_shift
    from scipy.ndimage import binary_erosion
    from mosaic_limb_pilot import export
    d=STAGE/"products"/pair
    d.mkdir(parents=True,exist_ok=True)
    reference=ROOT/"data/phase4/products"/pair/"observed_rgb_methane.tif"
    source_hash=digest(reference)
    label=ROOT/"data/phase4/labels"/(pair.split("__")[0]+".LBL")
    label_hash=digest(label)
    work=STAGE/"framelets"/pair
    with (d/"projection.log").open("a",encoding="utf-8") as log:
        result=subprocess.run(["wsl","-d","JOVIS-Ubuntu","-u","jovis","--","/opt/miniforge3/bin/conda","run","-n","isis","python","-B","scripts/run_label_calibration_batch.py","--worker",pair],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=2100)
    if result.returncode:raise RuntimeError(f"ISIS returned {result.returncode}; see projection.log")
    completed=len(list(work.glob("*/success")))
    total=len(list(work.glob("methane_METHANE_*.cub")))
    if completed<3 or total<completed:raise RuntimeError("Unexpected framelet inventory")
    out=d/"methane_label_geometry.tif"
    temp=d/"methane_building.tif"
    export(work,temp,reference)
    comparisons=[]
    valid_count=0
    with rasterio.open(temp) as ds,rasterio.open(reference) as original:
        if ds.crs!=original.crs or not ds.transform.almost_equals(original.transform) or ds.shape!=original.shape:raise ValueError("Output grid mismatch")
        for _,w in ds.block_windows(1):
            band=ds.read(1,window=w)
            valid_count+=int(np.count_nonzero((band>=0)&(band<4000)))
        if not valid_count:raise ValueError("No methane samples on the reference grid")
        for r in rr:
            width=7e6/abs(ds.transform.a)
            w=Window(float(r["column"])+.5-width/2,float(r["row"])+.5-width/2,width,width)
            a=ds.read(1,window=w,out_shape=(256,256),resampling=Resampling.bilinear,boundless=True,masked=True)
            with np.load(REV1/"records"/f"vortex_{int(r['catalog_index']):05d}.npz") as z:
                historic=z["observed"]; mask=z["valid_mask"]>0
            mask &= binary_erosion((~np.ma.getmaskarray(a))&(a.filled(-1)>=0)&(a.filled(4000)<4000),iterations=3)
            row=dict(catalog_index=r["catalog_index"],common_coverage=float(mask.mean()))
            if mask.mean()>=.60:
                green=historic[2].astype(float)
                for prefix,values in [("old",historic[0]),("new",a.filled(0))]:
                    dy,dx,score,zero=score_shift(values,green,mask)
                    row.update({prefix+"_dx":dx,prefix+"_dy":dy,prefix+"_peak":score,prefix+"_zero":zero})
            comparisons.append(row)
    if source_hash!=digest(reference) or label_hash!=digest(label):raise RuntimeError("Input hash changed during run")
    os.replace(temp,out)
    cols=["catalog_index","common_coverage","old_dx","old_dy","old_peak","old_zero","new_dx","new_dy","new_peak","new_zero"]
    with (d/"crop_diagnostics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(comparisons)
    return dict(status="reprojected_pending_alignment",completed_at=clock(),strips_projected=completed,strips_imported=total,eligible_native_pixels=valid_count,crops=len(rr),compared=sum("new_zero" in r for r in comparisons),reference_sha256=source_hash,label_sha256=label_hash,output_sha256=digest(out))
def main():
    if sys.argv[1:2]==["--worker"]:
        project_on_linux(sys.argv[2]);return
    STAGE.mkdir(parents=True,exist_ok=True)
    guard=STAGE/"batch.lock"
    # Creation is atomic. Preserve any stale lock for inspection following an interrupted run.
    with guard.open("x") as lock:lock.write(str(os.getpid()))
    try:
        rr=read(REV1/"phase5_dataset_manifest.csv")
        pairs={}
        for r in rr:pairs.setdefault(r["pair"],[]).append(r)
        pilots={"JNCR_2020154_27M00022_V01__JNCR_2020154_27C00023_V01","JNCR_2020313_30M00018_V01__JNCR_2020313_30C00019_V01","JNCR_2020207_28M00018_V01__JNCR_2020207_28C00017_V01"}
        entries={};jobs=[]
        for k in sorted(pairs,key=lambda k:-len(pairs[k])):
            lab=ROOT/"data/phase4/labels"/(k.split("__")[0]+".LBL")
            setting=re.search(r"DISTORTION_Y\s*=\s*([\d.]+)",lab.read_text())
            signoff=STAGE/"products"/k/"result.json"
            if k in pilots:entries[k]=dict(status="existing_development_pilot",crops=len(pairs[k]))
            elif not setting or float(setting[1])!=405.48:entries[k]=dict(status="no_matching_explicit_setting",crops=len(pairs[k]))
            elif signoff.exists():
                prior=json.loads(signoff.read_text())
                if digest(signoff.with_name("methane_label_geometry.tif"))!=prior["output_sha256"]:raise ValueError("Existing derived output changed")
                entries[k]=prior
            else:
                entries[k]=dict(status="queued",crops=len(pairs[k]));jobs.append(k)
        def progress():
            record(STAGE/"progress.json",dict(updated_at=clock(),counts=dict(Counter(e["status"] for e in entries.values())),pairs=entries))
        progress()
        for k in jobs:
            if shutil.disk_usage(STAGE).free<50*1024**3:raise RuntimeError("Insufficient remaining disk space for staging")
            entries[k].update(status="running",started_at=clock());progress()
            try:
                outcome=process(k,pairs[k])
                record(STAGE/"products"/k/"result.json",outcome)
                entries[k]=outcome
            except Exception as ex:
                entries[k].update(status="needs_inspection",error=str(ex),traceback=traceback.format_exc(),finished_at=clock())
            progress();print(k,entries[k]["status"],flush=True)
        print("Finished",dict(Counter(e["status"] for e in entries.values())),flush=True)
    finally:
        # Only remove this process's own transient lock in the new staging directory.
        if guard.is_file() and guard.read_text()==str(os.getpid()):guard.unlink()
if __name__=="__main__":main()

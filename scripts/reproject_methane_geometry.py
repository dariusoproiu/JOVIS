"""Build a separate, label-aware methane projection on an existing Phase 4 grid (WSL ISIS)."""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"data/qc_revision_1/geometry_products"
os.environ["ISISDATA"]=str(ROOT/"data/isisdata")

def run(args,directory,log):
    with log.open("a") as stream:
        result=subprocess.run(args,cwd=directory,stdout=stream,stderr=subprocess.STDOUT,timeout=230)
    return result.returncode==0

def correct(pair, *, preserve_native_camera=False, mask_high_tail=False, source_label=None, source_image=None):
    methane=pair.split("__")[0]
    if source_image is None:
        with (ROOT/"phase3b_training_candidates.csv").open(encoding="utf-8-sig") as f:
            row=next(r for r in csv.DictReader(f) if r["methane_rdr_pid"]==methane)
        src=ROOT/row["methane_path"].replace(chr(92),"/")
    else:
        src=source_image
    label=source_label if source_label is not None else ROOT/"data/phase4/labels"/(methane+".LBL")
    work=BASE/pair
    work.mkdir(parents=True,exist_ok=True)
    text=label.read_text()
    match=re.search(r'DISTORTION_Y\s*=\s*([\d.]+)',text)
    if not match and not preserve_native_camera: raise ValueError(f"No explicit detector setting in {label.name}")
    cy=float(match[1]) if match else None
    tif=next(p for p in (ROOT/"data").glob(f"phase4*/products/{pair}/observed_rgb_methane.tif"))
    grid=json.loads(tif.with_name("geometry.json").read_text())["channels"]["red"]
    # ISIS equirectangular uses CenterLatitude as the standard parallel.
    def param(key):
        return float(re.search(r'PARAMETER\["'+key+r'",([-+\d.eE]+)\]',grid["crs"])[1])
    std=param("standard_parallel_1")
    lon=param("central_meridian")
    resolution=grid["transform"][0]
    (work/"shared.map").write_text(f"""Group = Mapping
  ProjectionName = Equirectangular
  TargetName = JUPITER
  EquatorialRadius = 71492000 <meters>
  PolarRadius = 66854000 <meters>
  LatitudeType = Planetocentric
  LongitudeDirection = PositiveEast
  LongitudeDomain = 180
  PixelResolution = {resolution:.13f} <meters/pixel>
  CenterLatitude = {std:.13f}
  CenterLongitude = {lon:.13f}
End_Group
End
""")
    local=work/(methane+".LBL")
    shutil.copyfile(label,local)
    image=work/(methane+".IMG")
    if not src.is_file(): raise FileNotFoundError(src)
    if not image.exists(): image.symlink_to(src)
    if not (work/"methane_METHANE.lis").exists():
        if not run(["junocam2isis",f"from={local}","to=methane.cub"],work,work/"import.log"): raise RuntimeError("junocam2isis")
    def one(cube):
        item=work/cube.stem
        item.mkdir(exist_ok=True)
        if (item/"success").exists(): return True
        log=item/"processing.log"
        if not (item/"spiced").exists():
            if not run(["spiceinit",f"from={cube}","web=yes"],item,log):return False
            (item/"spiced").touch()
        masked=item/"masked.cub"
        if not run(["specpix",f"from={cube}",f"to={masked}",f"nullmin={4000 if mask_high_tail else 30000}","nullmax=32767"],item,log):return False
        data=masked.read_bytes()
        label_end=data.index(b"\nEnd\n")
        header=data[:label_end]
        offset=re.search(rb"INS-61504_FILTER_OFFSET\s*=\s*([\d.]+)",header)
        bore=float(re.search(rb"INS-61500_BORESIGHT_LINE\s*=\s*([\d.]+)",header)[1])
        value=offset[1] if preserve_native_camera else f"{bore-cy:.2f}".encode()
        if len(value)!=len(offset[1]) or float(offset[1])!=284.52: raise ValueError("Unexpected camera header")
        masked.write_bytes(data[:offset.start(1)]+value+data[offset.end(1):])
        ok=run(["cam2map",f"from={masked}",f"to={item/'map.cub'}",f"map={work/'shared.map'}","pixres=map","defaultrange=camera","interp=bilinear"],item,log)
        if ok:(item/"success").touch()
        return ok
    cubes=sorted(work.glob("methane_METHANE_*.cub"))
    with ThreadPoolExecutor(max_workers=4) as pool: outcomes=list(pool.map(one,cubes))
    print(pair,sum(outcomes),len(outcomes),flush=True)
    if sum(outcomes)<3:raise RuntimeError("Insufficient projected strips. Inspect per-strip logs.")
if __name__=="__main__":
    for pair in sys.argv[1:]: correct(pair)

"""Audit mission-wide measured overlap, spatial registration and unaltered RDR pixels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from phase7_geometry import ROOT, SOURCES, csv_write, json_write, radiance_quality, rows, splits
from screen_phase7_native_scenes import assess, slopes, STEPS

BASE = SOURCES / "mission_search"
AXES = np.array([71492.,71492.,66854.])
FIELDS = ("pair","orbit","split","gap_seconds","latitude","longitude_west","degree_x","degree_y",
          "scale_km","status","file","dx","dy","valid_pixels","quadrants","noise_ratio","core_fraction")


def init(inventory):
    global INVENTORY
    INVENTORY = inventory


@lru_cache(maxsize=32)
def native_observation(pid):
    with np.load(BASE / "poses" / f"{pid}.npz") as camera:
        shape = tuple(camera["shape"])
        bands = camera["bands"].tolist()
        frames = list(zip(camera["positions"], camera["rotations"]))
        band_offsets = dict(zip(bands, camera["cy"]))
    path = ROOT / INVENTORY[pid]["image"]
    if path.stat().st_size != np.prod(shape)*2:
        raise ValueError(f"Unexpected detector image size: {pid}")
    image = np.memmap(path, dtype=">u2", mode="r", shape=shape)
    return image, bands, band_offsets, frames


@lru_cache(maxsize=128)
def footprint(pid):
    with np.load(BASE / "footprints" / f"{pid}.npz") as data:
        return data["cells"],data["ground"],data["scale"]


def tiles(methane, rgb):
    a,b=footprint(methane),footprint(rgb)
    _, ia, ib=np.intersect1d(a[0],b[0],assume_unique=True,return_indices=True)
    desired=np.maximum(a[2][ia],b[2][ib])
    surface=(a[1][ia]+b[1][ib])*.5/AXES
    lat=np.arctan2(surface[:,2],np.hypot(surface[:,0],surface[:,1]))
    lon=-np.arctan2(surface[:,1],surface[:,0])
    result={}
    for latitude,longitude,km_per_pixel in zip(lat,lon,desired):
        if km_per_pixel > STEPS[-1]:
            continue
        level=int(np.searchsorted(STEPS,km_per_pixel))
        scale=STEPS[level]
        for phase in (0.,.5):
            lat_step=slopes(0,scale)[1]*128
            row=int(np.rint(latitude/lat_step-phase))
            fixed_lat=(row+phase)*lat_step
            if abs(fixed_lat)+64*slopes(fixed_lat,scale)[1] >= np.pi/2:
                continue
            bins=max(1,round(2*np.pi/(slopes(fixed_lat,scale)[0]*128)))
            col=round(longitude/(2*np.pi)*bins-phase)%bins
            fixed_lon=(col+phase)*2*np.pi/bins
            result[(level,row,col,int(phase*2))]=(fixed_lat,fixed_lon,scale)
    return result


def audit(job):
    row, destination = job
    methane, rgb = row["methane"],row["rgb"]
    pair=f"{methane}__{rgb}"
    orbit=int(row["orbit"])
    split=splits().get(orbit,"train")
    receipt=destination/"receipts"/f"{pair}.csv"
    if receipt.is_file():
        return pair,Counter(r["status"] for r in rows(receipt))
    first,second=native_observation(rgb),native_observation(methane)
    records=[]
    for grid,(lat,lon,scale) in sorted(tiles(methane,rgb).items()):
        result, parts, shift, sectors=assess(first,second,lat,lon,scale)
        filename=""
        valid_pixels=0
        ratio=core=""
        if parts:
            observed,valid,frames,approved=parts
            valid_pixels=int(valid.sum())
            ratio,core=radiance_quality(observed[0],valid)
            if ratio>.15 or core<.65:
                result="excessive_noise_or_fragmentation"
            else:
                filename=f"{pair}_"+"_".join(map(str,grid))+".npz"
                np.savez_compressed(destination/"windows"/filename,observed=observed,valid_mask=valid,
                                    source_frames=frames,aligned_quadrants=approved)
                result="verified_scene_pair"
        sx,sy=slopes(lat,scale)
        records.append(dict(pair=pair,orbit=orbit,split=split,gap_seconds=row["gap_seconds"],
                            latitude=np.rad2deg(lat),longitude_west=float((np.rad2deg(lon)+180)%360-180),
                            degree_x=np.rad2deg(sx),degree_y=np.rad2deg(sy),scale_km=scale,status=result,
                            file=filename,dx=shift[0] if shift else 0,dy=shift[1] if shift else 0,
                            valid_pixels=valid_pixels,quadrants=len(sectors),noise_ratio=ratio,core_fraction=core))
    csv_write(receipt,records,FIELDS)
    return pair,Counter(r["status"] for r in records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--priority",action="store_true")
    modes.add_argument("--local",action="store_true")
    modes.add_argument("--new-raw",action="store_true")
    parser.add_argument("--max-gap",type=float,default=600)
    parser.add_argument("--catalogue-only", action="store_true")
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    tag="_new" if args.new_raw else "_priority" if args.priority else "_local" if args.local else ""
    suffix = "_catalogue" if args.catalogue_only else ""
    destination = BASE / f"native_audit{tag}{suffix}"
    for directory in ("receipts","windows"):
        (destination/directory).mkdir(parents=True,exist_ok=True)
    images_file=BASE/f"images{tag}.csv"
    if not images_file.is_file():
        images_file=BASE/"images.csv"
    inventory={r["pid"]:r for r in rows(images_file) if r["status"]=="verified" and r["image"]}
    geometry=rows(BASE/f"footprint_pairs{tag}.csv")
    candidates=[r for r in geometry if float(r["gap_seconds"])<=args.max_gap]
    if args.catalogue_only:
        candidates = [r for r in candidates if 13 <= int(r["orbit"]) <= 36]
    known = set()
    for folder in (ROOT/"data/phase7_release",ROOT/"data/phase7_followup"):
        recon = folder/"reconstruction/manifest.csv"
        if recon.is_file():
            known.update(r["pair"] for r in rows(recon))
        paired = folder/"detection_paired/manifest.jsonl"
        if paired.is_file():
            known.update(json.loads(line)["pair"] for line in paired.read_text(encoding="utf-8").splitlines())
    selected=[r for r in candidates if all(r[x] in inventory for x in ("methane","rgb"))
              and f"{r['methane']}__{r['rgb']}" not in known]
    selected.sort(key=lambda r:(float(r["gap_seconds"])>180,-int(r["common_cells"])))
    print("Pair queue",len(candidates),"with verified raw",len(selected),flush=True)
    statuses=[]
    totals=Counter()
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(inventory,)) as pool:
        out={pool.submit(audit,(row,destination)):row for row in selected}
        for index,task in enumerate(as_completed(out),1):
            row=out[task]
            pair=f"{row['methane']}__{row['rgb']}"
            try:
                _,counts=task.result()
                totals.update(counts)
                accepted=counts["verified_scene_pair"]
                stat="usable_measured_windows" if accepted else "no_windows_passed"
                statuses.append(dict(row,pair=pair,disposition=stat,windows=accepted,error=""))
            except (OSError,ValueError,TypeError,KeyError) as error:
                statuses.append(dict(row,pair=pair,disposition="source_or_geometry_error",windows=0,error=str(error)))
            if index%25==0:
                print(index,"of",len(selected),dict(totals),flush=True)
    staged={f"{r['methane']}__{r['rgb']}" for r in selected}
    for r in candidates:
        pair=f"{r['methane']}__{r['rgb']}"
        if pair not in staged:
            disposition = "already_released" if pair in known else "raw_source_unavailable"
            statuses.append(dict(r,pair=pair,disposition=disposition,windows=0,error=""))
    json_write(destination/"summary.json",dict(candidates=len(candidates),available=len(selected),
               windows=totals,pairs=Counter(r["disposition"] for r in statuses),seconds=round(time.monotonic()-start)))
    if statuses:
        csv_write(destination/"pair_dispositions.csv",sorted(statuses,key=lambda r:r["pair"]))
    print(dict(totals),flush=True)


if __name__=="__main__":
    main()

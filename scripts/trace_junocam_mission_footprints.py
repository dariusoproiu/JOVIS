"""Crossmatch indexed JunoCam observations using reconstructed framelet geometry."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import time

import numpy as np
import spiceypy as spice

from phase7_geometry import ROOT, SOURCES, csv_write, json_write, rows
from stage_phase4b_alternate_rgb import parse_label, scalar, integer

BASE = SOURCES / "mission_search"
FOCAL = 10.95637 / .0074
AXES = np.array([71492.,71492.,66854.])
MESH = .009
SIDE = int(np.ceil(2 / MESH)) + 2
PIXELS = np.stack(np.meshgrid(np.linspace(24, 1623, 43), np.linspace(6, 121, 10)), axis=-1).reshape(-1,2)
OFFSETS = {"BLUE":1,"GREEN":2,"RED":3,"METHANE":4}


def load_kernels():
    data = ROOT / "data/isisdata"
    juno = data / "juno/kernels"
    base = data / "base/kernels"
    support = [base/"lsk/naif0012.tls", base/"pck/pck00009.tpc",
               base/"spk/de405.bsp", base/"spk/jup310.bsp",
               max((juno/"sclk").glob("*.tsc")), max((juno/"fk").glob("*.tf")),
               juno/"ik/juno_junocam_v03.ti"]
    prior = ROOT / "data/phase5/annotation_first/camera_kernels"
    for suffix in ("*.bsp","*.bc"):
        support += sorted({p.name:p for folder in (prior,BASE/"priority_kernels",BASE/"kernels") for p in folder.glob(suffix)}.values())
    for kernel in support:
        spice.furnsh(str(kernel))


def camera_rays(cy):
    distorted = PIXELS - [814.21, cy]
    undistorted = distorted.copy()
    for _ in range(6):
        r2 = np.sum(undistorted**2, axis=1)
        undistorted = distorted / (1 - 5.9624209455667325e-8*r2 + 2.7381910042256151e-14*r2**2)[:,None]
    return np.column_stack((undistorted / FOCAL, np.ones(len(undistorted))))


def surface_points(position, rotation, rays):
    v = rays @ rotation
    origin = position / AXES
    scaled = v / AXES
    a = np.sum(scaled**2, axis=1)
    b = scaled @ origin
    c = origin @ origin - 1
    discriminant = b**2 - a*c
    indices = np.flatnonzero(discriminant >= 0)
    if not len(indices):
        return np.empty((0,3)), np.empty(0)
    stop = (-b[indices] - np.sqrt(discriminant[indices])) / a[indices]
    ground = position + v[indices] * stop[:,None]
    sight = position-ground
    normal = ground / AXES**2
    emission = np.sum(normal*sight, axis=1)/(np.linalg.norm(normal,axis=1)*np.linalg.norm(sight,axis=1))
    keep = (stop > 0) & (emission >= .2)
    return ground[keep]/AXES, np.linalg.norm(sight[keep],axis=1)/FOCAL


def cell_ids(points):
    grid = np.floor((points+1)/MESH).astype(int)
    return (grid[:,0]*SIDE + grid[:,1])*SIDE + grid[:,2]


def footprint(row):
    pid = row["pid"]
    target = BASE / "poses" / f"{pid}.npz"
    receipt = BASE / "footprints" / f"{pid}.npz"
    if receipt.is_file() and target.is_file():
        with np.load(receipt) as existing:
            return dict(pid=pid,status="cached",cells=len(existing["cells"]),frame_errors=int(existing["frame_errors"]),error="")
    old = ROOT.parent / "JOVIS_team_handoff/team/camera" / f"{pid}.npz"
    if old.is_file():
        with np.load(old) as cache:
            shape, bands, cy, positions, matrices = [cache[x] for x in ("shape","bands","cy","positions","rotations")]
    else:
        text = (ROOT / row["label"]).read_text(encoding="ascii",errors="replace")
        h = parse_label(text)
        bands = re.findall(r"RED|GREEN|BLUE|METHANE", h["FILTER_NAME"])
        shape = [integer(h["LINES"]),integer(h["LINE_SAMPLES"])]
        if shape[1] != 1648 or shape[0] % (128*len(bands)):
            return dict(pid=pid,status="unsupported_frame_format",cells=0,frame_errors=0,error=str(shape))
        start = spice.scs2e(-61,scalar(h["SPACECRAFT_CLOCK_START_COUNT"]))
        delay = float(h["INTERFRAME_DELAY"].split()[0])+.001
        exposure = float(h["EXPOSURE_DURATION"].split()[0])/2000
        cy=[]
        for band in bands:
            key=f"INS-6150{OFFSETS[band]}_DISTORTION_Y"
            specific=re.search(key+r"\s*=\s*(-?[\d.]+)",text)
            cy.append(float(specific[1]) if specific else float(spice.gdpool(key,0,1)[0]))
        frame_count=shape[0]//(128*len(bands))
        positions=np.zeros((frame_count,3));matrices=np.zeros((frame_count,3,3))
        for index in range(frame_count):
            t=start+.06188+delay*index+exposure
            try:
                positions[index]=spice.spkpos("JUNO",t,"IAU_JUPITER","NONE","JUPITER")[0]
                matrices[index]=spice.pxform("IAU_JUPITER","JUNO_JUNOCAM",t)
            except spice.utils.exceptions.SpiceyError:
                continue
    valid = np.any(matrices, axis=(1,2))
    if not valid.any():
        return dict(pid=pid,status="no_reconstructed_pointing",cells=0,frame_errors=len(matrices),error="")
    by_band = []
    for offset in cy:
        rays=camera_rays(offset)
        chunks=[surface_points(p,r,rays) for p,r in zip(positions[valid],matrices[valid])]
        ground=np.concatenate([x for x,_ in chunks]);scale=np.concatenate([y for _,y in chunks])
        cells=cell_ids(ground)
        if not cells.size:
            return dict(pid=pid,status="no_sampled_planet_coverage",cells=0,frame_errors=int((~valid).sum()),error="")
        order=np.argsort(scale)
        _,select=np.unique(cells[order],return_index=True)
        index=order[select]
        by_band.append((cells[index],ground[index],scale[index]))
    best=by_band[list(bands).index("GREEN")] if "GREEN" in bands else by_band[0]
    cells,ground,scale=best
    intersection=np.logical_and.reduce([np.isin(cells,x) for x,_,_ in by_band])
    errors=int((~valid).sum())
    np.savez_compressed(target,shape=shape,bands=bands,cy=cy,positions=positions,rotations=matrices)
    np.savez_compressed(receipt,cells=cells[intersection],ground=ground[intersection],
                        scale=scale[intersection],frame_errors=errors)
    return dict(pid=pid,status="traced",cells=int(intersection.sum()),frame_errors=errors,error="")


def pair_records(selected, by_pair=None):
    if by_pair is None:
        by_pair = {}
    memory={}
    def cache(pid):
        if pid not in memory:
            f=BASE/"footprints"/f"{pid}.npz"
            if f.is_file():
                with np.load(f) as data:
                    memory[pid]=(data["cells"],data["ground"],data["scale"])
            else:
                memory[pid]=None
        return memory[pid]
    outputs=[]
    for row in selected:
        key=(row["methane"],row["rgb"])
        if key in by_pair:
            continue
        methane,rgb=map(cache,key)
        result=dict(row,common_cells=0,status="unavailable_footprint")
        if methane is not None and rgb is not None:
            common,mi,ci=np.intersect1d(methane[0],rgb[0],assume_unique=True,return_indices=True)
            result.update(common_cells=len(common),status="overlapping" if len(common) else "no_sampled_footprint_overlap")
        outputs.append(result)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--priority",action="store_true")
    modes.add_argument("--local",action="store_true")
    parser.add_argument("--checkpoint",action="store_true")
    modes.add_argument("--new-raw", action="store_true")
    args=parser.parse_args()
    for folder in ("poses","footprints"):
        (BASE/folder).mkdir(exist_ok=True,parents=True)
    label_file=BASE/("labels_checkpoint.csv" if args.checkpoint else "labels.csv")
    snapshots = [BASE / "labels_local.csv"] if args.local else [BASE / "labels.csv", label_file]
    inventory={r["pid"]:r for p in snapshots if p.is_file() for r in rows(p) if r["status"]=="verified"}
    pairs=rows(BASE/"time_candidates.csv")
    if args.priority:
        priority={(r["methane_rdr_pid"],r["rgb_rdr_pid"]) for r in rows(ROOT/"phase3b_mission_candidates.csv")
                  if int(r["orbit"])>46}
        pairs=[r for r in pairs if (r["methane"],r["rgb"]) in priority]
    if args.new_raw:
        raw = {r["pid"] for r in rows(BASE / "images_new.csv") if r["status"] == "verified"}
        audited = {(r["methane"], r["rgb"]) for r in rows(BASE / "native_audit_local/pair_dispositions.csv")}
        pairs = [r for r in pairs if r["methane"] in raw and r["rgb"] in raw
                 and (r["methane"], r["rgb"]) not in audited]
    if args.local:
        pairs = [r for r in pairs if r["methane"] in inventory and r["rgb"] in inventory]
    selected=sorted({r[k] for r in pairs for k in ("methane","rgb") if r[k] in inventory})
    start=time.monotonic()
    load_kernels()
    done=[]
    for index,pid in enumerate(selected,1):
        try:
            done.append(footprint(inventory[pid]))
        except (OSError,ValueError,TypeError,KeyError,spice.utils.exceptions.SpiceyError) as error:
            done.append(dict(pid=pid,status="geometry_error",cells=0,frame_errors=0,error=str(error)))
        if index%150==0:
            print("Pointing progress",index,"of",len(selected),Counter(r["status"] for r in done),flush=True)
    results=pair_records(pairs)
    tag="_new" if args.new_raw else "_priority" if args.priority else "_local" if args.local else ""
    if done:csv_write(BASE/f"footprint_sources{tag}.csv",done)
    if results:
        csv_write(BASE/f"footprint_dispositions{tag}.csv",results)
        csv_write(BASE/f"footprint_pairs{tag}.csv",[r for r in results if r["status"]=="overlapping"],list(results[0]))
    summary=dict(source_counts=Counter(r["status"] for r in done),pairs=Counter(r["status"] for r in results),
                 time_candidates=len(results),seconds=round(time.monotonic()-start),
                 priority=args.priority)
    json_write(BASE/f"footprint_summary{tag}.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    main()

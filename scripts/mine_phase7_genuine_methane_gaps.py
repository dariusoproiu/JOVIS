"""Find locally registered projected windows containing real missing methane pixels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from scipy import ndimage as ndi

from audit_restored_reconstruction import layers_at, rebuild
from build_phase7_gap_methane import UPPER, raw_spike_filter, source_receipts
from phase7_geometry import csv_write, json_write, splits
from screen_phase7_scene_pairs import jobs, match, quadrant_match
from train_phase7_ellipse_detector import cv2

SIDE = 128
MIN_GAP = 80
GRID_OFFSETS = sorted({(x,y) for x in (-128,-96,-64,-32,0,32,64,96,128)
                       for y in (-128,-96,-64,-32,0,32,64,96,128)
                       if 32 <= np.hypot(x,y) <= 146}, key=lambda p: np.hypot(*p))


def read_chip(ds, channel, x, y):
    return ds.read(channel, window=Window(x, y, SIDE, SIDE)).astype(np.float32)


def quick_bounds(ds, x, y):
    return x >= 0 and y >= 0 and x+SIDE <= ds.width and y+SIDE <= ds.height


def mask_gradient(image, measured):
    clean = np.where(measured, image, 0).astype(np.float32)
    scale = ndi.gaussian_filter(measured.astype(np.float32), 2.)
    smooth = ndi.gaussian_filter(clean, 2.) / np.maximum(scale, .001)
    valid = ndi.binary_erosion(measured,structure=np.ones((5,5)),border_value=0)
    return np.where(valid, clean-smooth,0).astype(np.float32), valid.astype(np.float32)


def one_way_mask_match(first, second, first_mask, second_mask):
    a, ma = mask_gradient(first,first_mask)
    b, mb = mask_gradient(second,second_mask)
    a, ma = a[6:-6,6:-6], ma[6:-6,6:-6]
    def corr(image,template):
        return cv2.matchTemplate(image,template,cv2.TM_CCORR)
    count = np.maximum(corr(mb,ma),1.)
    sum_a, sum_b = corr(mb,a),corr(b,ma)
    covariance = corr(b,a)-sum_a*sum_b/count
    vb= corr(b*b,ma)-sum_b*sum_b/count
    va= corr(mb,a*a)-sum_a*sum_a/count
    score=abs(covariance)/np.sqrt(np.maximum(va*vb,1e-6))
    score[count<1100]=0
    y,x=np.unravel_index(score.argmax(),score.shape)
    winner=float(score[y,x])
    if winner<.43 or abs(x-6)==6 or abs(y-6)==6:
        return None
    score[max(0,y-3):y+4,max(0,x-3):x+4]=0
    if winner-float(score.max())<.065:
        return None
    return np.array([x-6,y-6],dtype=float)


def dual_mask_match(first,second,first_mask,second_mask):
    forward=one_way_mask_match(first,second,first_mask,second_mask)
    reverse=one_way_mask_match(second,first,second_mask,first_mask)
    if forward is None or reverse is None or np.linalg.norm(forward+reverse)>1.5:
        return None
    return (forward-reverse)/2


def approved_sectors(visible, methane, physical, masked=False):
    accepted = []
    contradiction = 0
    for y in (0, 36, 72):
        for x in (0, 36, 72):
            section = np.s_[y:y+56, x:x+56]
            available = physical[:, section[0], section[1]]
            if not masked and not available.all():
                continue
            if (available[0]&available[2]).sum()<1500:
                continue
            g = visible[1][section]
            if masked:
                delta = dual_mask_match(methane[section],g,available[0],available[2])
            else:
                delta = match(methane[section],g,quadrant_match)
            if delta is None:
                continue
            if np.linalg.norm(delta) > 2:
                contradiction += 1
                continue
            if masked:
                controls = [dual_mask_match(visible[i][section],g,available[i+1],available[2]) for i in (0,2)]
            else:
                controls = [match(c[section], g, quadrant_match) for c in visible[[0,2]]]
            if any(d is None or np.linalg.norm(d)>2 for d in controls):
                continue
            accepted.append((x,y,float(np.linalg.norm(delta))))
    if contradiction or len(accepted)<2:
        return None
    if not any(max(abs(x-a),abs(y-b)) >= 56 for x,y,_ in accepted for a,b,_ in accepted):
        return None
    trustworthy = np.zeros((SIDE,SIDE),bool)
    for x,y,_ in accepted:
        trustworthy[y:y+56,x:x+56] = True
    return trustworthy, accepted


def coarse_rectangles(methane, rgb, orbit, anchors):
    width, height = rgb.width, rgb.height
    sx, sy = max(1, int(np.ceil(width/12))), max(1, int(np.ceil(height/12)))
    m = methane.read(1, out_shape=(sy,sx), resampling=Resampling.nearest)
    v = rgb.read([2,3,4], out_shape=(3,sy,sx), resampling=Resampling.nearest)
    m_ok = np.isfinite(m)&(m>0)&(m<4000)
    v_ok = (np.isfinite(v)&(v>0)&(v<30000)).all(axis=0)
    actual_missing = ~np.isfinite(m)|(m<=0)
    wy, wx = max(3,round(128*sy/height)), max(3,round(128*sx/width))
    mean = lambda a: ndi.uniform_filter(a.astype(np.float32),size=(wy,wx),mode="constant")
    in_rgb = mean(v_ok)
    in_methane = mean(m_ok)
    gap = mean(v_ok&actual_missing)
    valid = (in_rgb>.78) & (in_methane>.48) & (in_methane<.98) & (gap>.025)
    yy,xx=np.where(valid)
    rank = (in_rgb[yy,xx] + .65 * gap[yy,xx] + .35 * in_methane[yy,xx])
    kept=[]
    coordinates=[]
    for i in np.argsort(rank)[::-1]:
        y,x=int((yy[i]+.5)*height/sy)-64,int((xx[i]+.5)*width/sx)-64
        if not quick_bounds(rgb,x,y) or any(np.hypot(x-a,y-b)<81 for a,b in coordinates):
            continue
        coordinates.append((x,y))
        match_to_control = min(anchors,key=lambda rec: np.hypot(int(rec["x"])-x,int(rec["y"])-y),default=None)
        rec = dict(x=x,y=y,dx=0,dy=0,split=splits()[orbit],file="independent_scene_controls")
        if match_to_control and np.hypot(int(match_to_control["x"])-x,int(match_to_control["y"])-y)<220:
            for field in ("dx","dy","red_dx","red_dy","blue_dx","blue_dy","file"):
                if field in match_to_control:
                    rec[field]=match_to_control[field]
        kept.append(rec)
        if len(kept)>=180:
            break
    return kept


def inspect(job):
    pair, orbit, strips_folder, reference, rgb_path, anchors, destination, survey, masked = job
    cv2.setNumThreads(1)
    listings = []
    status = Counter()
    with ExitStack() as stack:
        m = stack.enter_context(rasterio.open(reference))
        rgb = stack.enter_context(rasterio.open(rgb_path))
        if m.crs != rgb.crs or not m.transform.almost_equals(rgb.transform):
            raise ValueError(f"{pair} grids differ")
        crs = CRS.from_user_input(rgb.crs)
        projection = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True, force_over=True)
        period = (projection.transform(360, 0)[0]-projection.transform(0,0)[0])/rgb.transform.a
        strips = []
        for i, done in enumerate(sorted(strips_folder.glob("*/success")), 1):
            frame = stack.enter_context(rasterio.open(done.parent/"map.cub"))
            x, y = (~rgb.transform)*(frame.transform.c, frame.transform.f)
            strips.append((i,frame,round(x),round(y),period))
        visited = set()
        if survey:
            anchors = coarse_rectangles(m, rgb, orbit, anchors)
        for rec in anchors:
            if len(listings)>=10:
                break
            sx, sy = int(rec["x"]), int(rec["y"])
            dx, dy = int(rec["dx"]), int(rec["dy"])
            colour_offsets = [(int(rec.get(c+"_dx") or 0),int(rec.get(c+"_dy") or 0)) for c in ("red","blue")]
            colour_offsets.insert(1,(0,0))
            probes = [(0,0),(-20,0),(20,0),(0,20),(0,-20)] if survey else GRID_OFFSETS
            for ox,oy in probes:
                x,y = sx+ox,sy+oy
                if (x,y) in visited or any(abs(x - r["x"])<96 and abs(y - r["y"])<96 for r in listings):
                    continue
                visited.add((x,y))
                mx,my = x-dx,y-dy
                if not quick_bounds(m,mx,my) or not all(quick_bounds(rgb,x-a,y-b) for a,b in colour_offsets):
                    continue
                status["probed"] += 1
                methane = read_chip(m,1,mx,my)
                absence = ~np.isfinite(methane) | (methane<=0)
                if absence.sum() < MIN_GAP or absence.mean()>.47:
                    continue
                visible = np.stack([read_chip(rgb,i,x-a,y-b) for i,(a,b) in enumerate(colour_offsets,2)])
                rgb_good = (np.isfinite(visible)&(visible>0)&(visible<30000)).all(axis=0)
                if rgb_good.mean()<.74 or (rgb_good&absence).sum()<MIN_GAP:
                    continue
                clean_range = np.concatenate((methane[None],visible))
                arranged, frames = rebuild(layers_at(strips,mx,my))
                source_gap = frames==0
                measured = (frames>0)&np.isfinite(methane)&(methane>0)&(methane<4000)
                if (rgb_good&source_gap).sum()<MIN_GAP or not np.array_equal(methane[measured],arranged[measured]):
                    continue
                status["independently_missing_pixel_candidate"] += 1
                plausible = np.isfinite(clean_range)&(clean_range>0)&(clean_range<UPPER[:,None,None])
                plausible[0] &= frames>0
                certainty = approved_sectors(visible,methane,plausible,masked)
                if certainty is None:
                    continue
                aligned, controls = certainty
                raw = np.where(plausible, clean_range, 0).astype(np.float32)
                usable = np.stack([raw_spike_filter(z,p,floor)
                                   for z,p,floor in zip(raw,plausible,(2.,4.,4.,4.))])
                stable = ndi.minimum_filter(frames,9)==ndi.maximum_filter(frames,9)
                central_distance = ndi.distance_transform_edt(~aligned)
                usable[0] &= stable & (central_distance<=32)
                usable[1:] &= (central_distance<=38)[None]
                distance = ndi.distance_transform_edt(~usable[0])
                gap = source_gap & usable[1:].all(axis=0) & (distance<=12)
                if gap.sum()<MIN_GAP or usable[0].sum()<4096:
                    continue
                joint = usable.all(axis=0)&aligned
                key = f"{pair}_{x}_{y}"
                target = "real_windows/" + key + ".npz"
                np.savez_compressed(destination/target, raw_observed=raw, source_valid_mask=plausible,
                                    band_valid_mask=usable, joint_valid_mask=joint, alignment_mask=aligned,
                                    target_valid_mask=joint, candidate_gap_mask=gap, source_missing_gap=gap,
                                    quality_gap=np.zeros_like(gap), methane_framelet=frames)
                listings.append(dict(id=key,pair=pair,orbit=orbit,split=rec["split"],tensor=target,
                                     x=x,y=y,methane_dx=dx,methane_dy=dy,source_anchor=rec["file"],
                                     validated_control_blocks=len(controls), max_residual_px=round(max(c[2] for c in controls),4),
                                     alignment_protocol="masked_bidirectional" if masked else "complete_bidirectional",
                                     true_missing_estimate_pixels=int(gap.sum())))
                status["retained_windows"]+=1
                if len(listings)>=10:
                    break
    return listings, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--survey",action="store_true")
    parser.add_argument("--masked-controls",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    (args.output/"real_windows").mkdir(exist_ok=True)
    by_pair = defaultdict(dict)
    for receipt, cohort, _ in source_receipts().values():
        if cohort.startswith("scene_audit"):
            key = (int(receipt["x"]),int(receipt["y"]))
            by_pair[receipt["pair"]][key] = receipt
    work = []
    for pair, orbit, strips, reference, rgb in jobs():
        if pair not in by_pair and not args.survey:
            continue
        records = sorted(by_pair[pair].values(), key=lambda r:(int(r["y"]),int(r["x"])))
        indices = np.linspace(0,len(records)-1,min(46,len(records)),dtype=int)
        work.append((pair,orbit,strips,reference,rgb,[records[index] for index in indices],args.output,args.survey,args.masked_controls))
    report = {}
    out = []
    with ProcessPoolExecutor(args.workers) as executor:
        tasks = {executor.submit(inspect, item):item[0] for item in work}
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                accepted, status = task.result()
                report[name] = dict(status)
                out.extend(accepted)
            except (OSError,ValueError,rasterio.errors.RasterioError) as error:
                report[name] = dict(error=str(error))
            print(name,report[name],flush=True)
    json_write(args.output/"true_gap_search.json",dict(pairs=report,windows=len(out),
        true_missing_pixels=sum(r["true_missing_estimate_pixels"] for r in out)))
    csv_write(args.output/"real_manifest.csv",sorted(out,key=lambda r:(r["split"],r["pair"],r["id"])),
              fields=None if out else ("id","pair","orbit","split","tensor"))
    print("Genuine missing-pixel windows",len(out),flush=True)


if __name__ == "__main__":
    main()

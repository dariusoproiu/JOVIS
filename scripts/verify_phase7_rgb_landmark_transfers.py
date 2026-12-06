"""Independently verify transfers through local RGB landmark registration."""
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from build_phase7_paired import coordinates
from phase7_geometry import CATALOG, RELEASE, SOURCES, degrees_per_pixel, longitude_delta, rows
from train_phase7_detector import scene_records

sys.path.insert(0,str(SOURCES/"python_deps"))
import cv2

PADDING=36
RADIUS=29
ORIGINALS=RELEASE/"detection_rgb"
OUT=SOURCES/"training_ready_2026-12-05"/"landmark_transfers"


@lru_cache(maxsize=384)
def green(path):
    with Image.open(path) as file:
        return np.asarray(file.convert("RGB"),dtype=np.float32)[:,:,1].copy()


@lru_cache(maxsize=64)
def receipts(cohort,pair):
    return {r["file"]:r for r in rows(SOURCES/cohort/"receipts"/f"{pair}.csv")}


def detail(data,usable):
    smooth=[]
    for sigma in (1.3,6):
        denom=ndimage.gaussian_filter(usable.astype(np.float32),sigma)
        blurred=ndimage.gaussian_filter(np.where(usable,data,0),sigma)
        smooth.append(blurred/np.maximum(denom,.015))
    value=smooth[0]-smooth[1]
    measured=value[usable]
    if len(measured)==0:
        return np.zeros_like(value)
    low,high=np.percentile(measured,[1,99])
    return np.where(usable,np.clip(value,low,high),0).astype(np.float32)


def grid_extension(lon,lat):
    def extend(x):
        n=np.arange(-PADDING,128+PADDING)
        extended=np.interp(n,np.arange(128),x)
        extended[n<0]=x[0]+n[n<0]*(x[1]-x[0])
        extended[n>=128]=x[-1]+(n[n>=128]-127)*(x[-1]-x[-2])
        return extended
    lon_line=np.rad2deg(np.unwrap(np.deg2rad(lon[64])))
    return np.meshgrid(extend(lon_line),extend(lat[:,64]))


def projected_reference(subject,lon,lat):
    sx,sy=degrees_per_pixel(subject["latitude"])
    x=192-longitude_delta(lon,subject["longitude_west"])/sx
    y=192-(lat-subject["latitude"])/sy
    inside=(x>=2)&(x<382)&(y>=2)&(y<382)
    if inside[PADDING:PADDING+128,PADDING:PADDING+128].sum()<2500:
        return None
    original=green(ORIGINALS/subject["image"])
    projected=ndimage.map_coordinates(original,[y,x],order=1,mode="constant",cval=0,prefilter=False)
    valid=ndimage.binary_erosion(inside&(projected>3),iterations=2)
    return detail(projected,valid),valid


def patches(scene,mask):
    records=[]
    for y in range(16,113,24):
        for x in range(16,113,24):
            patch=scene[y-12:y+13,x-12:x+13]
            valid=mask[y-12:y+13,x-12:x+13]
            if valid.sum()>=375 and np.std(patch[valid])>1.8:
                records.append((x,y,patch.copy(),valid.copy()))
    return records


def anchors(candidates,reference,ref_valid):
    output=[]
    for x,y,patch,mask in candidates:
        y0,x0=y+PADDING-RADIUS-12,x+PADDING-RADIUS-12
        section=np.s_[y0:y0+2*RADIUS+25,x0:x0+2*RADIUS+25]
        scan=reference[section]
        region=ref_valid[section]
        if scan.shape!=(2*RADIUS+25,)*2:
            continue
        scores=cv2.matchTemplate(scan,patch,cv2.TM_CCORR_NORMED,mask=np.uint8(mask)*255)
        overlap=cv2.matchTemplate(region.astype(np.float32),mask.astype(np.float32),cv2.TM_CCORR)
        scores=np.where((overlap>=.98*mask.sum())&np.isfinite(scores),scores,-1.)
        dy,dx=np.unravel_index(scores.argmax(),scores.shape)
        peak=scores[dy,dx]
        scores[max(0,dy-5):dy+6,max(0,dx-5):dx+6]=-1
        if peak<.64 or peak-scores.max()<.075 or not(0<min(dx,dy) and max(dx,dy)<2*RADIUS):
            continue
        output.append(((x,y),(x+dx-RADIUS,y+dy-RADIUS),float(peak)))
    return output


def verify(anchor_list):
    if len(anchor_list)<6:
        return None
    a=np.asarray([r[0] for r in anchor_list],dtype=np.float64)
    b=np.asarray([r[1] for r in anchor_list],dtype=np.float64)
    train=(np.rint((a[:,0]-16)/24)+np.rint((a[:,1]-16)/24))%2==0
    fits=[]
    for use in (train,~train):
        if use.sum()<3 or (~use).sum()<3:
            return None
        transform,inliers=cv2.estimateAffinePartial2D(a[use],b[use],method=cv2.RANSAC,
                         ransacReprojThreshold=2,maxIters=1000,confidence=.999)
        if transform is None or int(inliers.sum())<3:
            return None
        residual=np.linalg.norm(a[~use]@transform[:,:2].T+transform[:,2]-b[~use],axis=1)
        if (residual<=2.5).sum()<3:
            return None
        fits.append(transform)
    grid=np.array([[32,32,1],[96,32,1],[32,96,1],[96,96,1]])
    if np.linalg.norm(grid@(fits[0]-fits[1]).T,axis=1).max()>2.5:
        return None
    transform=np.mean(fits,axis=0)
    scale=np.linalg.norm(transform[:,0])
    angle=np.rad2deg(np.arctan2(transform[1,0],transform[0,0]))
    if not (.83<=scale<=1.17 and abs(angle)<=12):
        return None
    residual=np.linalg.norm(a@transform[:,:2].T+transform[:,2]-b,axis=1)
    good=residual<=2.5
    try:
        hull=ConvexHull(a[good])
    except QhullError:
        return None
    if hull.volume<1500:
        return None
    return transform,hull,int(good.sum()),float(np.mean(residual[good]))


def audit(scene,subjects,linked):
    source=scene["source"]
    receipt=receipts(source,scene["pair"])[Path(scene["tensor"]).name]
    lon,lat,to_pixel=coordinates(receipt,source)
    padding=grid_extension(lon,lat)
    with np.load(RELEASE/"detection_paired"/scene["tensor"]) as bands:
        raw=bands["observed"][2].astype(np.float32)
    visible=(raw>0)&(raw<30000)
    stations=patches(detail(raw,visible),visible)
    ids=[o["catalogue_id"] for o in scene["objects"]]
    linked_ids=set().union(*(linked[i] for i in ids))
    options=[]
    peak_controls=0
    for subject_id in sorted(linked_ids | set(scene["source_subjects"])):
        if subject_id not in subjects:
            continue
        ref=projected_reference(subjects[subject_id],*padding)
        if ref is None:
            continue
        marks=anchors(stations,*ref)
        peak_controls=max(peak_controls,len(marks))
        confirmed=verify(marks)
        if confirmed is not None:
            options.append((subject_id,*confirmed))
    return options,peak_controls


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[r for r in scene_records(RELEASE/"detection_paired") if r["objects"] and not r["extended_gap"]]
    refs={r["id"]:r for r in scene_records(ORIGINALS)}
    catalogue=json.loads((CATALOG/"JVH_vortices.json").read_bytes())
    linked=[{s["subject_id"] for s in r["extracts"]} for r in catalogue]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(20261205)
    result=[]
    for index,scene in enumerate(records,1):
        options,peak=audit(scene,refs,linked)
        entry=dict(scene_id=scene["id"],split=scene["split"],orbit=scene["orbit"],count=len(options),
                   maximum_anchor_proposals=peak,verified_objects=[])
        if options:
            ranked=sorted(options,key=lambda r:(-r[3],r[4],r[0]))
            sid,matrix,hull,hits,rmse=ranked[0]
            tests=np.array([[32,32,1],[96,32,1],[32,96,1],[96,96,1]])
            if any(np.linalg.norm(tests@(matrix-other).T,axis=1).max()>3 for _,other,_,count,_ in ranked[1:] if count>=hits-2):
                entry["status"]="reference_solutions_disagree"
            else:
                inverse=cv2.invertAffineTransform(matrix)
                entry.update(status="verified_rgb_landmarks",subject_id=sid,matched_landmarks=hits,
                             landmark_mean_residual_px=rmse,source_to_scene_affine=inverse.tolist())
                for obj in scene["objects"]:
                    if sid not in linked[obj["catalogue_id"]]:
                        continue
                    points=np.asarray(obj["polygon"])
                    amended=points@inverse[:,:2].T+inverse[:,2]
                    if (amended@hull.equations[:,:2].T+hull.equations[:,2]>3).any():
                        continue
                    entry["verified_objects"].append(dict(catalogue_id=obj["catalogue_id"],
                        adjusted_polygon=np.round(amended,4).tolist(),
                        center_shift_px=float(np.linalg.norm(amended.mean(0)-points.mean(0)))))
        else:
            entry["status"]="no_verified_landmarks"
        result.append(entry)
        if index%10==0:
            print(index,Counter(r["status"] for r in result),flush=True)
    (OUT/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(Counter(r["status"] for r in result),
          "objects",sum(len(r["verified_objects"]) for r in result),flush=True)


if __name__=="__main__":
    main()

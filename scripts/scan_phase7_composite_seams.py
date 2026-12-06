"""Scan for coherent radiometric steps after combining weak edges along candidate directions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scan_phase7_clean_photos import scene_records, write_rows


SIDE = 144
PAD = 32
SIZE = SIDE + PAD * 2
ROTATIONS = {
    angle: cv2.getRotationMatrix2D(((SIZE-1)/2, (SIZE-1)/2),angle,1)
    for angle in range(0,180,3)
}
EXTENT = cv2.copyMakeBorder(np.ones((SIDE,SIDE),np.float32),PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=0)
PROBES = ((22,82),(52,112),(82,142),(112,172),(142,202),(42,162),(65,185))
PROBE_WIDTH = 12


def prepare():
    output = {}
    for angle,matrix in ROTATIONS.items():
        coverage = cv2.warpAffine(EXTENT,matrix,(SIZE,SIZE))
        output[angle] = [(start,end,
             (coverage[:,start:end].reshape(SIZE,-1,PROBE_WIDTH).sum(axis=2) > 11.4))
             for start,end in PROBES]
    return output


PROBES_BY_ANGLE = prepare()


def strongest(image):
    small = cv2.resize(image,(SIDE,SIDE),interpolation=cv2.INTER_AREA).astype(np.float32)
    # Subtract the smoother cloud signal before looking for sharp colour steps.
    adjusted = cv2.GaussianBlur(small,(3,3),.65)-cv2.GaussianBlur(small,(0,0),3.7)
    field = cv2.copyMakeBorder(adjusted,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=(0,0,0))
    best = (0.,0,0,0,0)
    broad = (0.,0,0,0,0)
    for angle,matrix in ROTATIONS.items():
        rotated = cv2.warpAffine(field,matrix,(SIZE,SIZE))
        for start,end,raw_cov in PROBES_BY_ANGLE[angle]:
            cov=raw_cov[3:-3]&raw_cov[:-6]&raw_cov[6:]
            if not cov.any():
                continue
            profile = rotated[:,start:end].reshape(SIZE,-1,PROBE_WIDTH,3).mean(axis=2)
            step = ((profile[4:-2]+profile[5:-1]+profile[6:]) -
                    (profile[2:-4]+profile[1:-5]+profile[:-6])) / 3.
            direction = (step*cov[...,None]).sum(axis=1)
            direction /= np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-5)
            aligned = (step * direction[:,None]).sum(axis=2)
            aligned[~cov] = 0
            coherence = np.maximum(0,(aligned > .55).sum(axis=1)-1)
            strength = np.maximum(0,np.minimum(np.median(aligned,axis=1),10))
            peak = coherence * strength
            index = int(peak.argmax())
            candidate = (float(peak[index]),angle,index+3,start,end)
            if candidate>best:
                best = candidate
            confidence = (cov.sum(axis=1)>=5)*coherence*np.maximum(0,np.quantile(aligned,.30,axis=1))
            j = int(confidence.argmax())
            alternative=(float(confidence[j]),angle,j+3,start,end)
            if alternative>broad:
                broad=alternative
    return best,broad


def photo(work):
    base,row=work
    with Image.open(base/"rgb_geometry"/row["image"]) as item:
        im=np.asarray(item.convert("RGB"))
    primary,broad=strongest(im)
    return dict(id=str(row["id"]),orbit=row["orbit"],split=row["split"],projected_seam_score=round(primary[0],4),
                wide_seam_score=round(broad[0],4),angle=primary[1],line_y=primary[2],start_x=primary[3],end_x=primary[4])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    rows=scene_records(args.source/"rgb_geometry/manifest.jsonl")
    if args.quick:
        known={"77289857","77290099","77291174","77290124","77289797","77292256","77763346","77765796","77288649"}
        rows=[r for r in rows if str(r["id"]) in known] + [r for r in rows[220:240] if str(r["id"]) not in known]
    emitted=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(photo,((args.source,row) for row in rows)),1):
            emitted.append(row)
            if i%500==0:
                print("Independent seam projections",i,flush=True)
    write_rows(args.output/"projected_seams.csv",emitted)
    print("Independently projected",len(emitted),"RGB photos",flush=True)


if __name__=="__main__":
    main()


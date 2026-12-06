"""Blind spatial-block validation of a simple residual correction on label-aware projections."""
import sys
from contextlib import ExitStack
import json
import numpy as np
import rasterio
from scipy import ndimage
from pyproj import CRS
from scipy.signal import correlate
from rasterio.windows import Window
from revise_observed_corpus import OUT, rows,table

def highpass(a):
    a=a.astype(float)
    detail=ndimage.gaussian_filter(a,1.5)-ndimage.gaussian_filter(a,8)
    lo,hi=np.percentile(detail,[1,99])
    return np.clip(detail,lo,hi)

def match(m,r):
    # Look for the methane template in the visible image within +/-32 native pixels.
    t=highpass(m)[32:-32,32:-32]
    t=t-t.mean()
    detail=highpass(r)
    ones=np.ones_like(t)
    def conv(a,b):return correlate(a,b,mode="valid",method="fft")
    norm=conv(detail**2,ones)-conv(detail,ones)**2/t.size
    score=np.abs(conv(detail,t))/np.sqrt(np.maximum(norm*(t*t).sum(),1e-9))
    y,x=np.unravel_index(np.argmax(score),score.shape)
    rival=score.copy()
    rival[max(0,y-6):y+7,max(0,x-6):x+7]=0
    return int(y)-32,int(x)-32,float(score[y,x]),float(score[y,x]-rival.max())

def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    best=None; rank=(-1,-1)
    for trial in range(250):
        idx=rng.choice(len(x),3,replace=False)
        if np.linalg.matrix_rank(x[idx])<3: continue
        model=np.linalg.lstsq(x[idx],y[idx],rcond=None)[0]
        dist=np.linalg.norm(x@model-y,axis=1)
        inliers=dist<=3
        candidate=(int(inliers.sum()),-float(np.median(dist)))
        if candidate>rank:best=inliers;rank=candidate
    if best is None or best.sum()<4: return None
    return np.linalg.lstsq(x[best],y[best],rcond=None)[0]

def main(key):
    radius=key.endswith("_radius")
    if radius:key=key.removesuffix("_radius")+"_limb"
    limb=key.endswith("_limb")
    if limb:key=key.removesuffix("_limb")
    records=[r for r in rows(OUT/"phase5_dataset_manifest.csv") if key in r["pair"]]
    pair=records[0]["pair"]
    base=OUT/"geometry_pilot" if key=="27M00022" else OUT/"geometry_products"/pair
    if limb:base=OUT/"limb_adjusted_pj27"
    if radius:base=OUT/"limb_radius_pj27"
    controls=[]
    with ExitStack() as handles:
        orig=handles.enter_context(rasterio.open(records[0]["product"]))
        green=handles.enter_context(rasterio.open(base/"green.tif")) if limb else None
        corrected=handles.enter_context(rasterio.open(base/("methane.tif" if limb else "labelled_methane.tif")))
        par=orig.crs.to_dict()
        circumference=2*np.pi*CRS.from_user_input(orig.crs).ellipsoid.semi_major_metre*np.cos(np.deg2rad(par["lat_ts"]))/orig.transform.a
        for y in range(0,orig.height-159,160):
            for x in range(0,orig.width-159,160):
                w=Window(x,y,160,160)
                a=corrected.read(1,window=w)
                if a.min()<0 or a.max()>=4000:continue
                rgb=green.read([1],window=w) if limb else orig.read([2,3,4],window=w)
                if rgb.min()<0 or rgb.max()>=30000:continue
                dy,dx,peak,margin=match(a,rgb.mean(axis=0))
                strong=peak>=.45 and margin>=.06 and max(abs(dx),abs(dy))<30
                controls.append(dict(y=y+80,x=x+80,dy=dy,dx=dx,peak=peak,margin=margin,strong=int(strong),fold=(y//640+2*(x//640))%4))
    if controls:table(base/"native_controls.csv",controls)
    good=[c for c in controls if c["strong"]]
    if good:
        phase=np.array([c["x"] for c in good])*2*np.pi/circumference
        origin=np.angle(np.mean(np.exp(1j*phase)))*circumference/(2*np.pi)
    evaluations=[]
    for fold in range(4):
        train=[c for c in good if c["fold"]!=fold]
        val=[c for c in good if c["fold"]==fold]
        if len(train)<6 or not val:continue
        def xy(rr):return np.array([[1,((c["x"]-origin+circumference/2)%circumference-circumference/2)/1000,c["y"]/1000] for c in rr])
        def ds(rr):return np.array([[c["dy"],c["dx"]] for c in rr])
        model=fit(xy(train),ds(train),fold)
        if model is None:continue
        errors=np.linalg.norm(xy(val)@model-ds(val),axis=1)
        for c,e in zip(val,errors):evaluations.append(dict(**c,heldout_error=float(e)))
    if evaluations:table(base/"heldout_controls.csv",evaluations)
    e=np.array([v["heldout_error"] for v in evaluations])
    report=dict(pair=pair,native_screened=len(controls),strong=len(good),heldout=len(e),heldout_le_2=int((e<=2).sum()),heldout_error_quantiles=np.percentile(e,[50,90,95,100]).tolist() if e.size else [],required_native_accuracy=2,geometry_released=False)
    direct=np.array([np.hypot(c["dy"],c["dx"]) for c in good])
    report.update(direct_le_2=int((direct<=2).sum()),direct_error_quantiles=np.percentile(direct,[50,90,95,100]).tolist() if len(direct) else [])
    (base/"spatial_validation.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=="__main__":
    for key in sys.argv[1:]:main(key)

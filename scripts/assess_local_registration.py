"""Validate local methane-to-green displacements on disjoint pilot map windows.

All source products are opened read-only. Each invocation creates a fresh output
directory. No training or handoff manifests are changed.
"""
import csv
import json
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.signal import correlate
from scipy.spatial import ConvexHull, QhullError, cKDTree
from validate_spatial_controls import highpass
from revise_observed_corpus import OUT, rows

HALF=64
MARGIN=32
STEP=64
RADIUS=520

def locate(template_image,search_image):
    t=highpass(template_image)[MARGIN:-MARGIN,MARGIN:-MARGIN]
    t-=t.mean()
    s=highpass(search_image)
    def conv(a,b):
        return correlate(a,b,mode="valid",method="fft")
    ones=np.ones_like(t)
    var=conv(s*s,ones)-conv(s,ones)**2/t.size
    surface=abs(conv(s,t))/np.sqrt(np.maximum(var*(t*t).sum(),1e-9))
    y,x=np.unravel_index(surface.argmax(),surface.shape)
    peak=float(surface[y,x])
    rivals=surface.copy()
    rivals[max(0,y-6):y+7,max(0,x-6):x+7]=0
    if peak<.45 or peak-rivals.max()<.06 or max(abs(x-MARGIN),abs(y-MARGIN))>=30:return None
    # Estimate the peak between pixels from its local curvature.
    def sub(a,b,c):
        denom=2*(a-2*b+c)
        return np.clip((a-c)/denom,-.5,.5) if denom < -1e-9 else 0.
    return np.array([x-MARGIN+sub(surface[y,x-1],peak,surface[y,x+1]),y-MARGIN+sub(surface[y-1,x],peak,surface[y+1,x])]),peak

def get_controls(methane,green,channel,regions):
    result=[]
    def get(src,band,x,y):
        return src.read(band,window=Window(x-HALF,y-HALF,2*HALF,2*HALF))
    for y in range(HALF,methane.height-HALF,STEP):
        for x in range(HALF,methane.width-HALF,STEP):
            a=get(methane,1,x,y)
            if a.min()<0 or a.max()>=4000:continue
            b=get(green,channel,x,y)
            if b.min()<0 or b.max()>=30000:continue
            mt=locate(a,b)
            if mt is None:continue
            shift,peak=mt
            # Both matches use the same nominal center. Opposite estimates must close.
            rev=locate(b,a)
            if rev is None or np.linalg.norm(shift+rev[0])>1.5:continue
            dx,dy=(shift-rev[0])/2
            overlap=any(abs(x-cx)<HALF+128 and abs(y-cy)<HALF+128 for cx,cy in regions)
            interior=any(abs(x-cx)<=128-HALF and abs(y-cy)<=128-HALF for cx,cy in regions)
            result.append(dict(x=x,y=y,dx=float(dx),dy=float(dy),score=min(peak,rev[1]),panel_overlap=overlap,panel_interior=interior))
    return result

def local_prediction(point,controls):
    if len(controls)<6:return None
    xy=np.array([[c["x"],c["y"]] for c in controls])-point
    # Controls across a longitude discontinuity lie out of range and cannot influence the fit.
    dist=np.linalg.norm(xy,axis=1)
    idx=np.argsort(dist)
    idx=idx[dist[idx]<=RADIUS][:24]
    if len(idx)<6:return None
    delta=xy[idx]
    try: planes=ConvexHull(delta).equations
    except QhullError:return None
    if np.max(planes[:,-1])>1e-6:return None
    # Balance by proximity and limit the influence of isolated ambiguous correspondences.
    A=np.column_stack([np.ones(len(idx)),delta/200])
    uv=np.array([[controls[j]["dx"],controls[j]["dy"]] for j in idx])
    base=1/(1+(dist[idx]/160)**2);weight=base
    for _ in range(3):
        sw=np.sqrt(weight)[:,None]
        coef=np.linalg.lstsq(A*sw,uv*sw,rcond=None)[0]
        residual=np.linalg.norm(A@coef-uv,axis=1)
        weight=base*np.minimum(1,2/np.maximum(residual,.01))
    return coef[0]

def save(path,records):
    if not records:return
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def main(keys=None, staging=None):
    root=OUT if staging is None else staging
    run=root/"local_registration_checks"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True,exist_ok=False)
    totals=[]
    for key in keys or ["27M00022","30M00018"]:
        matching=[r for r in rows(OUT/"phase5_dataset_manifest.csv") if key in r["pair"]]
        if len({r["pair"] for r in matching})!=1:raise ValueError("Expected one exact source pair")
        record=matching[0]
        if staging is not None:
            mp=staging/"products"/record["pair"]/"methane_label_geometry.tif";gp=Path(record["product"]);channel=3
        elif key=="27M00022":
            base=OUT/"limb_adjusted_pj27";mp=base/"methane.tif";gp=base/"green.tif";channel=1
        else:
            base=OUT/"geometry_products"/record["pair"];mp=base/"labelled_methane.tif";gp=Path(record["product"]);channel=3
        panels=[(int(r["origin_native_col"])+128,int(r["origin_native_row"])+128) for r in rows(OUT/"landmark_review/landmarks_template.csv") if r["pair"]==record["pair"]]
        with rasterio.open(mp) as m,rasterio.open(gp) as g:
            assert m.transform.almost_equals(g.transform) and m.crs==g.crs and m.shape==g.shape
            controls=get_controls(m,g,channel,panels)
        save(run/(key+"_controls.csv"),controls)
        for rule in ["protected_panels","spatial_blocks"]:
            comparisons=[]
            for c in controls:
                x,y=c["x"],c["y"]
                if rule=="protected_panels":
                    if not c["panel_interior"]:continue
                    train=[t for t in controls if not t["panel_overlap"]]
                else:
                    if c["panel_overlap"]:continue
                    bx,by=x//256,y//256
                    # Hold the entire block out and exclude any intersecting input window.
                    train=[t for t in controls if not t["panel_overlap"] and (t["x"]//256,t["y"]//256)!=(bx,by) and (abs(t["x"]-x)>=2*HALF or abs(t["y"]-y)>=2*HALF)]
                pred=local_prediction(np.array([x,y]),train)
                if pred is None:continue
                observed=np.array([c["dx"],c["dy"]])
                comparisons.append(dict(x=x,y=y,dx=c["dx"],dy=c["dy"],pred_dx=pred[0],pred_dy=pred[1],before=np.linalg.norm(observed),after=np.linalg.norm(observed-pred)))
            save(run/(key+"_"+rule+".csv"),comparisons)
            error=np.array([c["after"] for c in comparisons])
            # Several validation windows may overlap one another; report a disjoint subset too.
            independent=[]
            for c in comparisons:
                if all(abs(c["x"]-r["x"])>=2*HALF or abs(c["y"]-r["y"])>=2*HALF for r in independent):independent.append(c)
            totals.append(dict(pair=key,check=rule,controls=len(controls),evaluated=len(comparisons),within_2=int((error<=2).sum()),independent=len(independent),independent_within_2=sum(r["after"]<=2 for r in independent),pre_median=float(np.median([r["before"] for r in comparisons])) if comparisons else None,post_median=float(np.median(error)) if len(error) else None,post_p95=float(np.percentile(error,95)) if len(error) else None))
            print(totals[-1],flush=True)
    (run/"summary.json").write_text(json.dumps(totals,indent=2,default=float))
    print(run,flush=True)
    return run
if __name__=="__main__":main(sys.argv[1:])

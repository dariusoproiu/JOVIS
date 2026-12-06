"""Apply a local registration on development crops fitted entirely from outside each crop.

Keep the observed green, label-aware methane, registered methane, and shared
support together as experimental products. Never use the crop being warped as
a source of control points.
"""
import sys
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates,minimum_filter
from scipy.interpolate import RegularGridInterpolator
from assess_local_registration import HALF,locate,local_prediction,save
from revise_observed_corpus import OUT,rows

def run_crop(c,points,m,g,gb,original_mask,out):
    s=3500000/float(c["source_pixel_size_x_m"])
    cx,cy=int(c["column"]),int(c["row"])
    h=int(np.ceil(s))
    x0,y0=cx-h,cy-h
    target=Window(x0,y0,2*h+1,2*h+1)
    if x0<32 or y0<32 or cx+h+32>=m.width or cy+h+32>=m.height:return None
    yy,xx=np.mgrid[y0:cy+h+1,x0:cx+h+1]
    # Exclude any control with a footprint intersecting this crop or its 32-pixel source halo.
    train=[p for p in points if abs(p["x"]-cx)>h+HALF+32 or abs(p["y"]-cy)>h+HALF+32]
    inverse=[dict(p,x=p["x"]+p["dx"],y=p["y"]+p["dy"]) for p in train]
    xs=np.linspace(x0,cx+h,max(2,int(np.ceil(2*h/16))+1))
    ys=np.linspace(y0,cy+h,max(2,int(np.ceil(2*h/16))+1))
    vectors=np.full((len(ys),len(xs),2),np.nan)
    for i,y in enumerate(ys):
        for j,x in enumerate(xs):
            pred=local_prediction(np.array([x,y]),inverse)
            if pred is not None:vectors[i,j]=pred
    shifts=RegularGridInterpolator((ys,xs),vectors)((yy,xx))
    support=np.isfinite(shifts).all(axis=-1)
    if not support.any():return dict(index=c["catalog_index"],pair=c["pair"],field_support=0.,safe_fraction=0.,vortex_safe=0.,tested=0,passed=0,worst_after="",status="no_bracketing_controls")
    shifts=np.nan_to_num(shifts)
    if np.max(abs(shifts))>=32:raise ValueError("Local solution exceeds source halo")
    native=m.read(1,window=Window(x0-32,y0-32,2*h+65,2*h+65))
    coords=[yy-y0+32-shifts[:,:,1],xx-x0+32-shifts[:,:,0]]
    registered=map_coordinates(native.astype(np.float32),coords,order=1,prefilter=False)
    clean=minimum_filter(((native>=0)&(native<4000)).astype(np.uint8),size=21,mode="constant").astype(float)
    source_valid=map_coordinates(clean,coords,order=1,prefilter=False)>=1-1e-8
    raw=native[32:-32,32:-32]
    green=g.read(gb,window=target)
    eligible=support & source_valid & (green>=0)&(green<30000)&(original_mask.read(1,window=target)>0)
    rx,ry=float(c["ellipse_radius_columns"]),float(c["ellipse_radius_rows"])
    roi=((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1
    errors=[]
    for i in range(0,2*h+2-2*HALF,2*HALF):
        for j in range(0,2*h+2-2*HALF,2*HALF):
            region=np.s_[i:i+2*HALF,j:j+2*HALF]
            if not eligible[region].all():continue
            after=locate(registered[region],green[region]);rev=locate(green[region],registered[region])
            if after is None or rev is None or np.linalg.norm(after[0]+rev[0])>1.5:continue
            residual=np.linalg.norm((after[0]-rev[0])/2)
            errors.append(float(residual))
    # Save the actual held-out test for review, including any failures and all missing support.
    np.savez_compressed(out/("catalog_"+c["catalog_index"]+".npz"),green=green,methane_before=raw,methane_corrected=registered,valid=eligible,ellipse=roi,native_x0=x0,native_y0=y0)
    return dict(index=c["catalog_index"],pair=c["pair"],field_support=float(support.mean()),safe_fraction=float(eligible.mean()),vortex_safe=float(eligible[roi].mean()),tested=len(errors),passed=sum(e<=2 for e in errors),worst_after=max(errors) if errors else "",status="research_pilot")
def main(folder,staging=None):
    run=Path(folder).resolve()
    root=OUT if staging is None else staging
    if run.parent!=(root/"local_registration_checks").resolve():raise ValueError("Expected a registration run")
    samples={r["catalog_index"]:r for r in rows(OUT/"phase5_dataset_manifest.csv")}
    selected=[r for r in rows(run/"catalogue_support.csv") if r["priority_for_independent_confirmation"]=="True"]
    out=run/("withheld_crops_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(exist_ok=False)
    reports=[]
    for k in sorted({r["pair"] for r in selected}):
        points=[{field:float(v[field]) for field in ["x","y","dx","dy"]} for v in rows(run/(k+"_controls.csv"))]
        targets=[samples[r["catalog_index"]] for r in selected if r["pair"]==k]
        assert all(r["split"]=="train" for r in targets)
        pair=targets[0]["pair"]
        if staging is not None:mp=staging/"products"/pair/"methane_label_geometry.tif";gp=Path(targets[0]["product"]);gb=3
        elif k=="27M00022":base=OUT/"limb_adjusted_pj27";mp=base/"methane.tif";gp=base/"green.tif";gb=1
        else:mp=OUT/"geometry_products"/pair/"labelled_methane.tif";gp=Path(targets[0]["product"]);gb=3
        with rasterio.open(mp) as m,rasterio.open(gp) as g,rasterio.open(OUT/"source_masks"/(pair+".tif")) as mask:
            assert m.crs==g.crs==mask.crs and m.transform.almost_equals(g.transform) and m.transform.almost_equals(mask.transform)
            for c in targets:
                report=run_crop(c,points,m,g,gb,mask,out)
                if report is not None: reports.append(report)
    save(out/"crop_results.csv",reports)
    print("selected",len(selected),"evaluated",len(reports),"windows",sum(r["tested"] for r in reports),"within two",sum(r["passed"] for r in reports),"output",out)
    return reports
if __name__=="__main__":main(sys.argv[1])

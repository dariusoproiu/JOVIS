"""Estimate held-out raw detector limb residuals, independently of RGB/methane texture."""
import sys,json,warnings
import os
from pathlib import Path
import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from scipy import ndimage as nd
from scipy.optimize import least_squares
from revise_observed_corpus import ROOT,OUT,table
warnings.filterwarnings("ignore",category=NotGeoreferencedWarning)

def measure(em,raw):
    m=(em>=0)&(em<=90)
    if m.all() or not m.any():return []
    inside=nd.distance_transform_edt(m)-nd.distance_transform_edt(~m)
    gy,gx=np.gradient(nd.gaussian_filter(inside,2))
    border=m & ~nd.binary_erosion(m)
    edge=np.column_stack(np.where(border))
    picks=[]; measurements=[]
    for y,x in edge:
        if not (29<=y<raw.shape[0]-29 and 29<=x<raw.shape[1]-29): continue
        if any((y-py)**2+(x-px)**2<24**2 for py,px in picks):continue
        picks.append((y,x))
        ny,nx=gy[y,x],gx[y,x]; norm=np.hypot(ny,nx)
        if norm < .5:continue
        ny,nx=ny/norm,nx/norm
        d=np.arange(-25,26); t=np.arange(-5,6)[:,None]
        yy=y+ny*d+nx*t;xx=x+nx*d-ny*t
        profiles=nd.map_coordinates(raw.astype(float),[yy,xx],order=1)
        if (profiles<0).any() or (profiles>29000).any():continue
        v=np.median(profiles,axis=0)
        ext=np.median(v[:5]);inter=np.median(v[-5:]);amplitude=inter-ext
        if amplitude<max(60,3*np.std(v[:7]),1.5*np.std(v[-7:])):continue
        derv=np.gradient(nd.gaussian_filter1d(v,1.3)); j=np.argmax(derv)
        if not 5<j<45 or derv[j]<.065*amplitude:continue
        # Isolate a single positive brightness edge, avoiding clouds and ambiguous profiles.
        rival=derv.copy();rival[max(0,j-3):j+4]=0
        if rival.max()>.85*derv[j]:continue
        measurements.append(dict(y=int(y),x=int(x),ny=ny,nx=nx,displacement=float(d[j]+.5),contrast=amplitude))
    return measurements

def estimate(rr):
    A=np.array([[r["ny"],r["nx"]] for r in rr]); b=np.array([r["displacement"] for r in rr])
    if os.environ.get("JOVIS_LIMB_MODEL")=="radius":
        A=np.column_stack([A,np.ones(len(rr))])
    return least_squares(lambda p:A@p-b,np.zeros(A.shape[1]),loss="soft_l1",f_scale=1.5).x

def main(role):
    samples=[]
    for p in sorted((OUT/"limbs_pj27"/role).glob("*.cub")):
        src=ROOT/"data/phase3b/pilot_pj27"
        if role=="methane":src=src/"masked"
        with rasterio.open(p) as c,rasterio.open(src/p.name) as s:rr=measure(c.read(1),s.read(1))
        for r in rr:samples.append(dict(frame=int(p.stem.split("_")[-1]),**r))
    base=OUT/"limbs_pj27"
    if not samples:return
    table(base/(role+"_controls.csv"),samples)
    p=estimate(samples)
    errors=[];estimates=[]
    for f in range(4):
        train=[r for r in samples if (r["frame"]//5)%4!=f]
        val=[r for r in samples if (r["frame"]//5)%4==f]
        if not train or not val:continue
        pred=estimate(train);estimates.append(pred.tolist())
        for r in val:errors.append(abs(pred[:2]@[r["ny"],r["nx"]]+(pred[2] if len(pred)>2 else 0)-r["displacement"]))
    report=dict(role=role,samples=len(samples),frames=len(set(r["frame"] for r in samples)),correction_dy_dx=p.tolist(),fold_estimates=estimates,heldout_abs_error=np.percentile(errors,[50,90,95,100]).tolist(),raw_abs_error=np.percentile(np.abs([r["displacement"] for r in samples]),[50,90,95,100]).tolist())
    suffix="_radius_validation.json" if len(p)>2 else "_validation.json"
    report["correction_dy_dx"]=p[:2].tolist()
    if len(p)>2:report["apparent_limb_intercept"]=p[2]
    (base/(role+suffix)).write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=="__main__":
    for role in sys.argv[1:]:main(role)

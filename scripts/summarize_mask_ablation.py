"""Compare coverage on the same 59 native windows under each intermediate mask."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from revise_observed_corpus import ROOT,rows,table
def main():
    exp=ROOT/"data/phase6_checked_experiment";dest=ROOT/"data/image_review"
    manifest=rows(exp/"manifest.csv");masks=defaultdict(list);total=Counter()
    for r in manifest:
        name=Path(r["patch_path"]).name
        with np.load(dest/"mask_ablation/windows"/name) as f:
            with np.load(exp/r["patch_path"]) as z:assert np.array_equal(z["valid_mask"]>0,f["dominant_four_screens"])
            for k in f.files:
                m=f[k];masks[(r["pair"],k)].append((int(r["native_x"]),int(r["native_y"]),m));total[k]+=int(m.sum())
    decisions=defaultdict(set)
    for c in rows(ROOT/"phase5_vortex_product_matches.csv"):
        x,y=int(c["column"]),int(c["row"]);a,b=float(c["ellipse_radius_columns"]),float(c["ellipse_radius_rows"])
        if a<=0 or b<=0:continue
        ref=masks.get((c["pair"],"original_safe"),[])
        if not any(X-a<=x<X+128+a and Y-b<=y<Y+128+b for X,Y,_ in ref):continue
        l,t=int(np.floor(x-a)),int(np.floor(y-b));r,s=int(np.ceil(x+a))+1,int(np.ceil(y+b))+1
        yy,xx=np.ogrid[t:s,l:r];roi=((xx-x)/a)**2+((yy-y)/b)**2<=1
        split=next(v["split"] for v in manifest if v["pair"]==c["pair"])
        for k in total:
            v=np.zeros_like(roi)
            for X,Y,m in masks[c["pair"],k]:
                L,T=max(X,l),max(Y,t);R,B=min(X+128,r),min(Y+128,s)
                if R>L and B>T:v[T-t:B-t,L-l:R-l]|=m[T-Y:B-Y,L-X:R-X]
            if v[roi].mean()>=.95:decisions[k,split].add(c["catalog_index"])
    rr=[dict(mask=k,pixel_fraction=float(n/(len(manifest)*128**2)),**{s:len(decisions[k,s]) for s in ["train","validation","test"]}) for k,n in total.items()]
    table(dest/"mask_comparison.csv",rr);print(rr)
if __name__=="__main__":main()

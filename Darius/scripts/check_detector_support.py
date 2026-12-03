"""Count catalogued ellipses covered by the union of checked target pixels per source."""
import csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from revise_observed_corpus import ROOT,rows,table

def main():
    exp=ROOT/"data/phase6_checked_experiment"
    union=defaultdict(list)
    for r in rows(exp/"manifest.csv"):
        with np.load(exp/r["patch_path"]) as z:m=z["valid_mask"].astype(bool)
        union[r["pair"]].append((int(r["native_x"]),int(r["native_y"]),m,r["split"]))
    records=[]
    for c in rows(ROOT/"phase5_vortex_product_matches.csv"):
        if c["pair"] not in union:continue
        x,y=int(c["column"]),int(c["row"]);a,b=float(c["ellipse_radius_columns"]),float(c["ellipse_radius_rows"])
        if min(a,b)<=0:continue
        windows=union[c["pair"]]
        if not any(X-a<=x<X+128+a and Y-b<=y<Y+128+b for X,Y,_,_ in windows):continue
        l,t=int(np.floor(x-a)),int(np.floor(y-b));r,s=int(np.ceil(x+a))+1,int(np.ceil(y+b))+1
        yy,xx=np.ogrid[t:s,l:r];roi=((xx-x)/a)**2+((yy-y)/b)**2<=1
        v=np.zeros_like(roi)
        for X,Y,m,split in windows:
            L,T=max(X,l),max(Y,t);R,B=min(X+128,r),min(Y+128,s)
            if R>L and B>T:v[T-t:B-t,L-l:R-l]|=m[T-Y:B-Y,L-X:R-X]
        records.append(dict(pair=c["pair"],orbit=c["orbit"],split=windows[0][-1],index=c["catalog_index"],reference_ellipse_safe_fraction=float(v[roi].mean())))
    table(exp/"detector_ellipse_support.csv",records)
    for split in ["train","validation","test"]:
        rr=[r for r in records if r["split"]==split and r["reference_ellipse_safe_fraction"]>=.95]
        print(split,len({r["index"] for r in rr}),Counter(r["orbit"] for r in rr))
if __name__=="__main__":main()

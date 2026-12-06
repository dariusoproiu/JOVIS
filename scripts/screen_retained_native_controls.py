"""Find independent, nonoverlapping native control windows across all retained parent products."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.windows import Window
from revise_observed_corpus import ROOT,OUT,rows,table
from validate_spatial_controls import match

def main():
    by=defaultdict(list)
    for r in rows(OUT/"phase5_dataset_manifest.csv"): by[r["pair"]].append(r)
    summary=[];hits=[]
    for pair,rr in by.items():
        windows=set()
        with rasterio.open(rr[0]["product"]) as ds,rasterio.open(OUT/"source_masks"/(pair+".tif")) as mask:
            half_width=7e6/abs(ds.transform.a)/2
            for r in rr:
                cy,cx=int(r["row"]),int(r["column"])
                for y in range(max(0,int(np.ceil((cy-half_width)/160))),min((ds.height-160)//160,int(np.floor((cy+half_width-160)/160)))+1):
                    for x in range(max(0,int(np.ceil((cx-half_width)/160))),min((ds.width-160)//160,int(np.floor((cx+half_width-160)/160)))+1):windows.add((y*160,x*160))
            tested=strong=flat=0
            for y,x in sorted(windows):
                w=Window(x,y,160,160)
                if not mask.read(1,window=w).all():continue
                a=ds.read(window=w)
                dy,dx,peak,margin=match(a[0],a[1:].mean(axis=0))
                tested+=1
                if peak<.45 or margin<.06 or max(abs(dy),abs(dx))>=30:continue
                strong+=1;within=np.hypot(dy,dx)<=2
                flat+=int(within)
                hits.append(dict(pair=pair,split=rr[0]["split"],row=y+80,column=x+80,dy=dy,dx=dx,peak=peak,margin=margin,within_2=int(within)))
        summary.append(dict(pair=pair,split=rr[0]["split"],orbit=rr[0]["orbit"],retained_crops=len(rr),eligible_native_windows=tested,strong_controls=strong,within_two=flat))
    table(OUT/"retained_native_parent_screen.csv",summary)
    if hits:table(OUT/"retained_native_controls.csv",hits)
    print("parents",len(summary),"screened",sum(r["eligible_native_windows"] for r in summary),"reliable controls",len(hits),"within two",sum(r["within_2"] for r in hits),"parents with close control",sum(r["within_two"]>0 for r in summary),flush=True)
if __name__=="__main__":main()

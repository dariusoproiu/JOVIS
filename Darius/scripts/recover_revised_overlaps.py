"""Recover unique catalogue entries from alternate already-mapped, fully covered observations."""
from collections import Counter,defaultdict
import math
import hashlib
import json
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from revise_observed_corpus import ROOT,OUT,rows,table,patch_support
from build_phase5b_dataset import training_statistics,ellipse_mask

def main():
    kept=rows(OUT/"phase5_dataset_manifest.csv")
    known={r["catalog_index"] for r in kept}
    splits={r["orbit"]:r["split"] for r in rows(ROOT/"phase5_dataset_manifest.csv")}
    original={r["catalog_index"]:r for r in rows(ROOT/"phase5_patch_qc.csv")}
    pairs={r["pair"]:r for r in rows(OUT/"pair_audit.csv")}
    raw={r["methane_rdr_pid"]:r for r in rows(ROOT/"phase3b_core_pair_qc.csv")}
    options=defaultdict(list)
    for r in rows(ROOT/"phase5_vortex_product_matches.csv"):
        idx=r["catalog_index"]
        if idx in known or idx not in original or r["ellipse_fully_valid"]!="true":continue
        if r["pair"]==original[idx]["pair"] or pairs[r["pair"]]["status"]=="hold_bright_tail":continue
        options[idx].append(r)
    audit=[]
    for idx,rr in sorted(options.items(),key=lambda x:int(x[0])):
        for r in sorted(rr,key=lambda x:-float(x["ellipse_radius_columns"])*float(x["ellipse_radius_rows"])):
            with rasterio.open(r["product"]) as ds:
                px,py=abs(ds.transform.a),abs(ds.transform.e)
                w,h=7e6/px,7e6/py
                rx=float(r["ellipse_radius_columns"])*256/w
                ry=float(r["ellipse_radius_rows"])*256/h
                if max(rx,ry)>127.5 or min(rx,ry)<2:continue
                limit=float(raw[r["pair"].split("__")[0]]["rgb_maximum"])
                safe=patch_support(ds,r,limit)
                win=Window(float(r["column"])+.5-w/2,float(r["row"])+.5-h/2,w,h)
                a=ds.read(window=win,out_shape=(4,256,256),out_dtype="float32",boundless=True,fill_value=ds.nodata,resampling=Resampling.bilinear)
                v=safe & np.isfinite(a).all(axis=0) & (a>=0).all(axis=0) & (a[0]<4000) & (a[1:]<=limit).all(axis=0)
            ellipse=ellipse_mask(rx,ry);roi=ellipse&v;frac=v.mean();rf=roi.sum()/max(1,ellipse.sum())
            if frac<.8 or rf<.95 or not (a[:,v].std(axis=1)>0).all():continue
            dest=OUT/"records"/f"vortex_{int(idx):05d}.npz"
            a[:,~v]=0
            np.savez_compressed(dest,observed=a,valid_mask=v.astype("uint8"),vortex_mask=roi.astype("uint8"))
            kept.append(dict(r,patch_status="accepted",patch_rejection_reason="",patch_path=str(dest),patch_size=256,context_meters=7000000,source_pixel_size_x_m=px,source_pixel_size_y_m=py,valid_fraction=frac,patch_ellipse_radius_columns=rx,patch_ellipse_radius_rows=ry,split=splits[r["orbit"]],original_sha256="new_source",tensor_sha256=hashlib.sha256(a.tobytes()+v.tobytes()+roi.tobytes()).hexdigest()))
            audit.append(dict(catalog_index=idx,previous_pair=original[idx]["pair"],replacement_pair=r["pair"],split=splits[r["orbit"]],valid_fraction=frac,roi_fraction=rf))
            break
    if audit:
        table(OUT/"alternate_source_recoveries.csv",audit)
        kept.sort(key=lambda r:int(r["catalog_index"]))
        table(OUT/"phase5_dataset_manifest.csv",kept)
        counts=Counter(r["pair"] for r in kept)
        for k,p in pairs.items():
            p["after"]=counts[k]
            if counts[k]:p["status"]="locally_retained"
        table(OUT/"pair_audit.csv",list(pairs.values()))
        (OUT/"phase5_train_normalization.json").write_text(json.dumps(training_statistics(kept),indent=2))
    print("Recovered",len(audit),"from",len(options),"eligible catalogue IDs. Final",len(kept),flush=True)
if __name__=="__main__":main()

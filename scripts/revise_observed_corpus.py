"""Conservative, versioned training subset derived from the existing four-band TIFFs."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import sys

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/qc_revision_1"
BASE = ROOT / "data/phase5/patches/records"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def table(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review_image(path, bands, valid, safe):
    def stretch(x):
        lo, hi = np.percentile(x[valid], (2, 98))
        return (255*np.clip((x.astype(float)-lo)/max(1, hi-lo), 0, 1)).astype("uint8")
    rgb = np.stack([stretch(x) for x in bands[1:]], axis=-1)
    methane = np.repeat(stretch(bands[0])[:,:,None], 3, axis=2)
    for a in [rgb,methane]:
        a[~valid] = 24
    overlay = methane.copy()
    overlay[valid & ~safe] = [220,55,60]
    canvas = Image.new("RGB",(3*rgb.shape[1],rgb.shape[0]+26))
    draw = ImageDraw.Draw(canvas)
    for i,(a,label) in enumerate(zip([rgb,methane,overlay],["RGB","Observed methane (2-98%)","Red: excluded or held"])):
        canvas.paste(Image.fromarray(a),(i*rgb.shape[1],26))
        draw.text((i*rgb.shape[1]+4,5),label)
    canvas.save(path)


def patch_support(ds,r,rgb_max):
    # Test the native source footprint plus a guard around extreme pixels before interpolation.
    width = 7e6 / abs(ds.transform.a)
    height = 7e6 / abs(ds.transform.e)
    xs = float(r["column"])+.5 + (np.arange(256)+.5-128)*width/256
    ys = float(r["row"])+.5 + (np.arange(256)+.5-128)*height/256
    px,py = np.floor(xs).astype(int),np.floor(ys).astype(int)
    halo = 10
    sx,sy = math.ceil(width/256)+1,math.ceil(height/256)+1
    x0,y0 = px.min()-sx-halo,py.min()-sy-halo
    w = Window(x0,y0,px.max()+sx+halo-x0+1,py.max()+sy+halo-y0+1)
    a = ds.read(window=w,boundless=True,fill_value=ds.nodata)
    missing = (a==ds.nodata).any(axis=0)
    # 4000 is a conservative working envelope for this baseline; original measurements are retained.
    anomaly = (~missing) & ((a<0).any(axis=0) | (a[0]>=4000) | (a[1:]>rgb_max).any(axis=0))
    unsafe = ndimage.maximum_filter(anomaly,size=2*halo+1) | missing
    unsafe = ndimage.maximum_filter(unsafe,size=(2*sy+1,2*sx+1),mode="constant",cval=True)
    return ~unsafe[np.ix_(py-y0,px-x0)]


def run():
    manifest = rows(ROOT/"phase5_dataset_manifest.csv")
    pair_rows = rows(ROOT/"phase4b_final_manifest.csv")
    raw = {r["methane_rdr_pid"]:r for r in rows(ROOT/"phase3b_core_pair_qc.csv")}
    by_pair = defaultdict(list)
    for r in manifest:
        by_pair[r["pair"]].append(r)
    for name in ("records","previews","masks"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    kept,audit,pairs = [],[],[]
    for p in pair_rows:
        pair = p["pair"]
        if p["usable_for_phase5"] != "true":
            pairs.append(dict(pair=pair,status=p["final_status"],before=0,after=0))
            continue
        source = raw[p["methane_rdr_pid"]]
        # Distinct extreme bright population below the instrument ceiling; withhold the observation.
        hold = float(source["methane_p999"])>=4000 and float(source["methane_maximum"])<30000
        product = Path(p["product"])
        with rasterio.open(product) as ds:
            h = max(1,round(768*ds.height/max(ds.height,ds.width)))
            w = max(1,round(768*ds.width/max(ds.height,ds.width)))
            a = ds.read(out_shape=(4,h,w))
            v = (a!=ds.nodata).all(axis=0)
            if v.any():
                preview_safe = v & (a>=0).all(axis=0) & (a[0]<4000)
                if hold: preview_safe[:]=False
                review_image(OUT/"previews"/(pair+".png"),a,v,preview_safe)
            before = len(kept)
            for r in by_pair[pair]:
                f = BASE / Path(r["patch_path"]).name
                reason = ""
                if hold: reason = "unresolved_raw_bright_tail"
                elif max(float(r[k]) for k in ("patch_ellipse_radius_rows","patch_ellipse_radius_columns"))>127.5:
                    reason = "ellipse_extends_outside_patch"
                fraction = roi_fraction = 0.
                if not reason:
                    with np.load(f) as z:
                        a=z["observed"]; v=z["valid_mask"].astype(bool); roi=z["vortex_mask"].astype(bool)
                    safe=v & patch_support(ds,r,float(source["rgb_maximum"]))
                    safe &= (a>=0).all(axis=0) & (a[0]<4000) & (a[1:]<=float(source["rgb_maximum"])).all(axis=0)
                    fraction=safe.mean()
                    yy,xx=np.ogrid[:256,:256]
                    ellipse=((xx-127.5)/float(r["patch_ellipse_radius_columns"]))**2+((yy-127.5)/float(r["patch_ellipse_radius_rows"]))**2<=1
                    roi_fraction=(roi&safe).sum()/max(1,ellipse.sum())
                    if fraction<.8: reason="insufficient_safe_coverage"
                    elif roi_fraction<.95: reason="insufficient_safe_vortex_coverage"
                    else:
                        a[:,~safe]=0
                        dest=OUT/"records"/f.name
                        np.savez_compressed(dest,observed=a,valid_mask=safe.astype("uint8"),vortex_mask=(roi&safe).astype("uint8"))
                        np.savez_compressed(OUT/"masks"/f.name,valid=np.packbits(safe))
                        kept.append(dict(r,patch_path=str(dest),valid_fraction=f"{fraction:.9f}",original_sha256=checksum(f),tensor_sha256=hashlib.sha256(a.tobytes()+safe.tobytes()+(roi&safe).tobytes()).hexdigest()))
                audit.append(dict(pair=pair,catalog_index=r["catalog_index"],split=r["split"],decision=reason or "retain",safe_fraction=fraction,roi_fraction=roi_fraction))
        after=len(kept)-before
        pairs.append(dict(pair=pair,status="hold_bright_tail" if hold else ("locally_retained" if after else "no_retained_patches"),before=len(by_pair[pair]),after=after))
    table(OUT/"pair_audit.csv",pairs)
    table(OUT/"patch_audit.csv",audit)
    table(OUT/"phase5_dataset_manifest.csv",kept)
    from build_phase5b_dataset import training_statistics
    (OUT/"phase5_train_normalization.json").write_text(json.dumps(training_statistics(kept),indent=2))
    print(Counter(r["decision"] for r in audit),Counter(r["split"] for r in kept),flush=True)


if __name__=="__main__": run()

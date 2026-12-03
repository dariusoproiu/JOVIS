"""Extract measured native windows for a bounded RGB-to-methane experiment."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image,ImageDraw
from assess_local_registration import locate
from revise_observed_corpus import ROOT,OUT,rows,table
from run_label_calibration_batch import STAGE

def offset(a,b):
    f,r=locate(a,b),locate(b,a)
    if f is None or r is None or np.linalg.norm(f[0]+r[0])>1.5:return None
    return float(np.linalg.norm((f[0]-r[0])/2))

def main(review,work):
    work.mkdir(parents=True,exist_ok=False)
    (work/"windows").mkdir()
    sources={r["catalog_index"]:r for r in rows(OUT/"phase5_dataset_manifest.csv")}
    files={}
    for directory in [review,STAGE/"local_registration_checks",OUT/"local_registration_checks"]:
        for p in directory.rglob("catalog_*.npz"):files.setdefault(p.stem,p)
    stats=[]; manifest=[];seen=set()
    for r in rows(review/"crop_decisions.csv"):
        if r["decision"]!="passed_measured_windows_and_coverage":continue
        idx=r["index"];row=sources[idx]
        with np.load(files["catalog_"+idx]) as z:
            a=z["methane_corrected"];g=z["green"];m=z["valid"];roi=z["ellipse"];x0=int(z["native_x0"]);y0=int(z["native_y0"])
        with rasterio.open(row["product"]) as ds:
            for y in range(0,a.shape[0]-127,128):
                for x in range(0,a.shape[1]-127,128):
                    sl=np.s_[y:y+128,x:x+128]
                    if not m[sl].all():continue
                    mg=offset(a[sl],g[sl])
                    if mg is None or mg>2:continue
                    rgb=ds.read([2,3,4],window=Window(x0+x,y0+y,128,128))
                    rg=offset(rgb[0],g[sl]);bg=offset(rgb[2],g[sl]);gg=offset(rgb[1],g[sl])
                    ok=all(v is not None and v<=2 for v in [rg,gg,bg])
                    stats.append(dict(index=idx,split=row["split"],x=x+x0,y=y+y0,methane_green=mg,red_green=rg,green_reference=gg,blue_green=bg,passed=ok))
                    key=(row["pair"],x+x0,y+y0)
                    if not ok or key in seen:continue
                    seen.add(key)
                    obs=np.concatenate([a[sl][None],rgb]).astype(np.float32)
                    assert np.isfinite(obs).all() and obs.min()>=0 and obs[0].max()<4000 and obs[1:].max()<30000
                    name=f"{idx}_{x+x0}_{y+y0}.npz"
                    path=work/"windows"/name
                    np.savez_compressed(path,observed=obs,valid_mask=np.ones((128,128),np.uint8),vortex_mask=roi[sl].astype(np.uint8))
                    manifest.append(dict(catalog_index=idx,pair=row["pair"],orbit=row["orbit"],split=row["split"],color=row["color"],native_x=x+x0,native_y=y+y0,patch_path=str(path)))
    if stats:table(work/"window_checks.csv",stats)
    if manifest:table(work/"manifest.csv",manifest)
    print("windows",Counter(r["split"] for r in manifest),"checked",len(stats))
    if set(r["split"] for r in manifest)!={"train","validation","test"}:return
    data=np.concatenate([np.load(r["patch_path"])["observed"].reshape(4,-1) for r in manifest if r["split"]=="train"],axis=1)
    (work/"normalization.json").write_text(json.dumps(dict(mean=data.mean(axis=1,dtype=float).tolist(),std=data.std(axis=1,dtype=float).tolist(),median=np.median(data,axis=1).tolist())))
    for i in range(0,len(manifest),12):
        sheet=Image.new("RGB",(840,((min(12,len(manifest)-i)+2)//3)*156),"white");draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(manifest[i:i+12]):
            with np.load(r["patch_path"]) as z:a=z["observed"]
            def stretch(v):
                lo,hi=np.percentile(v,[1,99]);return np.uint8(np.clip((v-lo)/max(hi-lo,1),0,1)*255)
            x=(j%3)*280;y=(j//3)*156
            sheet.paste(Image.fromarray(np.stack([stretch(v) for v in a[1:]],axis=-1)),(x,y))
            sheet.paste(Image.fromarray(stretch(a[0])),(x+130,y))
            draw.text((x,y+130),f"PJ{r['orbit']} #{r['catalog_index']}  RGB | methane",fill="black")
        sheet.save(work/f"observations_{i:03}.png")
if __name__=="__main__":main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

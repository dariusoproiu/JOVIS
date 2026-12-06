"""Show projected observations at native sampling, separating display from pixel eligibility."""
from gallery_image_versions import publish
import sys,json,html,csv
from pathlib import Path
from contextlib import ExitStack
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter, distance_transform_edt
import rasterio
from rasterio.windows import Window
from pyproj import CRS,Transformer
from PIL import Image,ImageDraw,ImageFont
from revise_observed_corpus import ROOT,OUT,rows,table
from run_label_calibration_batch import STAGE

BASE=ROOT/"data/image_review"
DEST=BASE/"observed_gallery"
MISSING=[53,62,73]
BACKGROUND=[12,16,23]
N=640
font=ImageFont.truetype("segoeui.ttf",17)

def colors(x, methane=False):
    vals=x[np.isfinite(x)]
    if not len(vals):return np.zeros(x.shape,np.uint8)
    low,mid,high=np.percentile(vals,[.5,85,99.8])
    if methane:
        core=vals[(vals>=0)&(vals<4000)]
        if len(core)>=100:
            knee=max(float(np.percentile(core,99)),low+1)
            if high>max(4000,4*knee):
                midtones=213*np.clip((x-low)/(knee-low),0,1)
                highlights=42*np.log1p(np.maximum(x-knee,0)/knee)/np.log(high/knee)
                return np.uint8(np.nan_to_num(np.clip(midtones+highlights,0,255)))
    # Preserve midtone cloud contrast in observations with exceptionally bright tails.
    mid=max(mid,low+1);high=max(high,mid+1)
    if high-mid>3*(mid-low):
        base=195*np.clip((x-low)/(mid-low),0,1)
        bright=60*np.log1p(8*np.clip((x-mid)/(high-mid),0,1))/np.log(9)
        result=base+bright
    else:result=255*np.clip((x-low)/(high-low),0,1)
    return np.uint8(np.nan_to_num(result))

def panels(a):
    rgb=np.stack([colors(ch) for ch in a[1:]],axis=-1);rgb[~np.isfinite(a[1:]).all(0)]=MISSING
    methane=np.repeat(colors(a[0],methane=True)[:,:,None],3,axis=2);methane[~np.isfinite(a[0])]=MISSING
    return rgb,methane

def save(name,rgb,methane,status,legend,offset=None):
    h,w=rgb.shape[:2]
    im=Image.new("RGB",(2*w,h+85),"white");draw=ImageDraw.Draw(im)
    for j,(label,pic) in enumerate([("Observed RGB",rgb),("Observed methane band",methane)]):
        im.paste(Image.fromarray(pic),(j*w,32));draw.text((j*w+8,4),label,fill="black",font=font)
    draw.text((8,h+35),legend,fill="black",font=font)
    draw.text((8,h+58),status,fill="#59381b",font=font)
    im.save(name,compress_level=3)
    with Image.open(name) as check:
        a=np.asarray(check);assert np.array_equal(a[32:32+h,:w],rgb) and np.array_equal(a[32:32+h,w:],methane)

def render(r,status):
    pair=r["pair"];file=ROOT/"data/phase4/products"/pair/"observed_rgb_methane.tif"
    corrected=STAGE/"products"/pair/"methane_label_geometry.tif"
    if not corrected.exists():corrected=OUT/"geometry_products"/pair/"labelled_methane.tif"
    if not corrected.exists() and "27M00022" in pair:corrected=OUT/"geometry_pilot/labelled_methane.tif"
    wrapped=BASE/"periodic_methane"/(pair+".tif")
    if wrapped.exists():corrected=wrapped
    with ExitStack() as stack:
        ds=stack.enter_context(rasterio.open(file));ch=stack.enter_context(rasterio.open(corrected)) if corrected.exists() else ds
        assert ds.transform.almost_equals(ch.transform) and ds.crs==ch.crs and ds.shape==ch.shape
        axis=(np.arange(N)+.5-N/2)/(N/2-7);u,v=np.meshgrid(axis,-axis);disk=u*u+v*v<=1;z=np.sqrt(np.maximum(0,1-u*u-v*v))
        B,L=np.deg2rad([float(r["latitude_centric"]),float(r["longitude_east"])])
        lat=np.rad2deg(np.arcsin(np.clip(v*np.cos(B)+z*np.sin(B),-1,1)));lon=np.rad2deg(L+np.arctan2(u,z*np.cos(B)-v*np.sin(B)))
        crs=CRS.from_user_input(ds.crs);proj=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
        locations=[]
        for wrap in (0,-360,360):
            with np.errstate(invalid="ignore"):
                x,y=(~ds.transform)*proj.transform(lon+wrap,lat)
            k=np.where(disk&(x>=0)&(x<ds.width)&(y>=0)&(y<ds.height))
            if len(k[0]):locations.append((k,y[k].astype(int),x[k].astype(int)))
        a=np.full((4,N,N),np.nan,np.float32)
        for j,(src,band) in enumerate([(ch,1),(ds,2),(ds,3),(ds,4)]):
            native=src.read(band)
            for k,yy,xx in locations:
                values=native[yy,xx];ok=(values!=src.nodata)&~np.isfinite(a[j][k]);a[j,k[0][ok],k[1][ok]]=values[ok]
            del native
        rgb,m=panels(a);rgb[~disk]=m[~disk]=BACKGROUND
        stem=pair.split("__")[0]
        note=stem+"   |   "+status
        save(DEST/"planet"/(pair+".png"),rgb,m,note,"Footprint-centred globe   |   Grey: outside displayed footprint")
        valid=np.isfinite(a[0])
        screen=valid&((a[0]<0)|(a[0]>=4000))
        qc=m.copy();qc[screen]=[245,154,51]
        im=Image.fromarray(qc);im.save(DEST/"screen"/(pair+".png"),compress_level=3)
        # Choose a well-covered, textured location for a direct, unresampled TIFF cutout.
        f=min(1,1000/max(ds.shape));hh,ww=[max(1,round(t*f)) for t in ds.shape]
        gs=ds.read(3,out_shape=(hh,ww)).astype(float);ms=ch.read(1,out_shape=(hh,ww)).astype(float)
        shared=(gs!=ds.nodata)&(ms!=ch.nodata);positive=shared&(gs>0)&(ms>0)
        if not positive.any():positive=shared
        if not shared.any():raise ValueError(pair+" empty source overlap")
        norm=colors(np.where(positive,gs,np.nan)).astype(float)/255
        width=max(3,round(400*f));support=uniform_filter(positive.astype(float),width,mode="constant")
        texture=uniform_filter(abs(norm-gaussian_filter(norm,2)),width,mode="constant")
        score=(.015+texture)*support**4*np.sqrt(np.maximum(norm,.01))
        iy,ix=np.unravel_index(np.argmax(np.where(shared,score,-1)),score.shape)
        cy=round((iy+.5)*ds.height/hh);cx=round((ix+.5)*ds.width/ww)
        win=Window(max(0,min(ds.width-512,cx-256)),max(0,min(ds.height-512,cy-256)),512,512)
        native=[]
        for src,band in [(ch,1),(ds,2),(ds,3),(ds,4)]:
            vals=src.read(band,window=win,boundless=True,fill_value=src.nodata).astype(float);vals[vals==src.nodata]=np.nan;native.append(vals)
        rgb2,m2=panels(np.array(native))
        save(DEST/"detail"/(pair+".png"),rgb2,m2,note,f"Native 512-pixel cutout   |   Map scale {abs(ds.transform.a)/1000:.1f} km/pixel   |   Grey: no projected sample")
        return dict(pair=pair,status=status,methane_samples=int(valid.sum()),above_or_below_display_screen=int(screen.sum()),native_x=int(win.col_off),native_y=int(win.row_off),detail_methane_pixels=int(np.isfinite(native[0]).sum()),detail_rgb_pixels=int(np.isfinite(native[1:]).all(0).sum()))

def main():
    for folder in ["planet","screen","detail"]:(DEST/folder).mkdir(parents=True,exist_ok=True)
    source=rows(BASE/"planet_views.csv");used={}
    for window in rows(ROOT/"data/phase6_checked_experiment/manifest.csv"):
        used.setdefault(window["pair"],[]).append(window["split"])
    audit={r["pair"]:r["status"] for r in rows(OUT/"pair_audit.csv")};results=[]
    for r in source:
        if len(sys.argv)>1 and not any(s in r["pair"] for s in sys.argv[1:]):continue
        pair=r["pair"]
        if pair in used:
            splits=set(used[pair])
            assert len(splits)==1
            role={"train":"training","validation":"validation","test":"testing"}[splits.pop()]
            count=len(used[pair])
            status=f"Used in Phase 6? Yes ({role}, {count} window{'s' if count!=1 else ''})"
        else:
            reason="bright methane values" if audit[pair]=="hold_bright_tail" else "no selected windows"
            status=f"Used in Phase 6? No ({reason})"
        results.append(render(r,status))
    if len(results)!=len(source):return
    table(DEST/"verification.csv",results)
    cards=[]
    for r in sorted(results,key=lambda r:(r["pair"] not in used,r["pair"])):
        p=r["pair"];links=[('planet','Globe'),('detail','Native detail'),('screen','Brightness flags')]
        links=' | '.join(f'<a href="{folder}/{p}.png">{label}</a>' for folder,label in links)
        more=BASE/"native_details"/(p+".png")
        if more.exists():links+=f' | <a href="../native_details/{p}.png">Strip comparison</a>'
        cards.append(f'<article><a href="planet/{p}.png"><img loading="lazy" src="planet/{p}.png"></a><b>{p.split("__")[0]}</b><p>{r["status"]}</p>{links}</article>')
    (DEST/"index.html").write_text('<!doctype html><meta charset=utf-8><title>JOVIS observations</title><style>body{font:16px system-ui;margin:2em;color:#20252a}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1.2em}img{width:100%}b{display:block}p{margin:.4em 0}a{color:#175583}</style><h1>JOVIS observations</h1><p><a href="../cut_review/index.html">Inspect the original detector strips, cuts and repairs for every pair</a></p><p>Globe and native detail show the measured values with a display-only brightness stretch. In extreme methane scenes, highlights are compressed to preserve visible cloud contrast. The original paired map shows only the shared four-band footprint. Adjusted methane views may extend beyond it. Grey marks missing coverage in the displayed map. Brightness flags mark methane values outside the working range in orange. Strip comparisons, where available, include a display-only adjustment.</p><main>'+''.join(cards)+'</main>',encoding="utf-8")
    publish(DEST/"index.html",DEST)
if __name__=="__main__":main()

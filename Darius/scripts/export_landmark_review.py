"""Export blinded interior landmark panels on two development observations."""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image,ImageDraw,ImageFont
from revise_observed_corpus import OUT,rows,table

def panel(a):
    valid=(a>=0)&(a<30000)
    lo,hi=np.percentile(a[valid],[1,99])
    gray=np.uint8(255*np.clip((a.astype(float)-lo)/max(hi-lo,1),0,1))
    gray[~valid]=0
    return Image.fromarray(gray).resize((512,512),resample=Image.Resampling.NEAREST).convert("RGB")
def main():
    dest=OUT/"landmark_review";dest.mkdir(exist_ok=True)
    items=[]
    font=ImageFont.truetype("segoeui.ttf",16)
    for k in ["27M00022","30M00018"]:
        r=next(r for r in rows(OUT/"phase5_dataset_manifest.csv") if k in r["pair"])
        base=OUT/"limb_adjusted_pj27" if k=="27M00022" else OUT/"geometry_products"/r["pair"]
        controls=sorted([x for x in rows(base/"native_controls.csv") if x["strong"]=="1"],key=lambda x:-float(x["peak"]))
        chosen=[]
        for c in controls:
            y,x=int(c["y"]),int(c["x"])
            if any(max(abs(yy-y),abs(xx-x))<260 for yy,xx in chosen):continue
            with rasterio.open(base/("methane.tif" if k=="27M00022" else "labelled_methane.tif")) as m,rasterio.open(base/"green.tif" if k=="27M00022" else r["product"]) as g:
                y0=max(0,min(m.height-256,y-128));x0=max(0,min(m.width-256,x-128))
                w=Window(x0,y0,256,256)
                a=m.read(1,window=w);b=g.read(1 if k=="27M00022" else 3,window=w)
            canvas=Image.new("RGB",(1100,580),"white")
            draw=ImageDraw.Draw(canvas)
            name=f"{k}_{len(chosen)+1:02d}"
            for j,(label,band) in enumerate([("Green filter",b),("Methane filter",a)]):
                im=panel(band)
                off=32+550*j
                draw.text((off,3),label+"  |  "+name,fill="black",font=font)
                canvas.paste(im,(off,32))
                for z in range(0,256,32):
                    draw.text((off+2*z,546),str(z),fill="black",font=font)
                    draw.text((off-30,32+2*z),str(z),fill="black",font=font)
            canvas.save(dest/(name+".png"))
            items.append(dict(panel=name,pair=r["pair"],origin_native_row=y0,origin_native_col=x0,green_local_x="",green_local_y="",methane_local_x="",methane_local_y="",feature_description="",confidence=""))
            chosen.append((y,x))
            if len(chosen)>=4:break
    table(dest/"landmarks_template.csv",items)
    (dest/"README.md").write_text("""# Interior landmark review

Each panel shows the same 256 by 256 native-pixel map window in the green and methane filters. The plot scales run from 0 to 255 in each image. PJ27 includes the first limb-derived correction for each filter. PJ30 includes the label-derived methane correction. These two flybys both belong to the development split.

Independently identify a compact feature visible in both panels, such as the same isolated vortex center or cloud intersection. Enter each location as a separate (x, y) in local native coordinates, with a physical description and uncertainty. Duplicate the CSV row to record other well-separated features. Leave ambiguous features blank. Texture screening selected these windows. It does not supply a ground-truth match. The panel set can diagnose the remaining offset and is not a representative release test of all flybys.
""",encoding="utf-8")
    print(len(items),"panels")
if __name__=="__main__":main()

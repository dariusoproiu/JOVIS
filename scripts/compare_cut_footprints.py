"""Trace displayed methane footprint changes on the exact gallery globe grid."""
import html,json
from contextlib import ExitStack
import numpy as np
from PIL import Image,ImageDraw
import rasterio
from pyproj import CRS,Transformer
from render_full_observations import N,MISSING,BACKGROUND,colors,OUT,STAGE,BASE,ROOT,rows,table

def compare():
    dest=BASE/'cut_review'
    results=rows(dest/'pair_findings.csv')
    views={r['pair']:r for r in rows(BASE/'planet_views.csv')}
    for r in results:
        p=r['pair']
        current=STAGE/'products'/p/'methane_label_geometry.tif'
        if not current.exists():current=OUT/'geometry_products'/p/'labelled_methane.tif'
        if not current.exists() and '27M00022' in p:current=OUT/'geometry_pilot/labelled_methane.tif'
        fixed=BASE/"periodic_methane"/(p+".tif")
        with Image.open(BASE/'observed_gallery/planet'/(p+'.png')) as im:
            rgb=np.asarray(im.crop((0,32,N,32+N))); ch=np.asarray(im.crop((N,32,N*2,N+32)))
        def observed(a):return ~((a==MISSING).all(2)|(a==BACKGROUND).all(2))
        old=observed(rgb);new=observed(ch);r['new_globe_samples_after_wrap']=0
        r['geometry_variant']='label-adjusted' if current.is_file() else 'original paired grid'
        r['globe_old_only']=int((old&~new).sum());r['globe_adjusted_only']=int((new&~old).sum())
        if not current.is_file():
            r["globe_old_only"]=r["globe_adjusted_only"]=0
            continue
        v=views[p];axis=(np.arange(N)+.5-N/2)/(N/2-7);u,w=np.meshgrid(axis,-axis)
        disk=u*u+w*w<=1;z=np.sqrt(np.maximum(0,1-u*u-w*w))
        B,L=np.deg2rad([float(v['latitude_centric']),float(v['longitude_east'])])
        lat=np.rad2deg(np.arcsin(np.clip(w*np.cos(B)+z*np.sin(B),-1,1)));lon=np.rad2deg(L+np.arctan2(u,z*np.cos(B)-w*np.sin(B)))
        with rasterio.open(ROOT/'data/phase4/products'/p/'observed_rgb_methane.tif') as ds,rasterio.open(current) as dc:
            crs=CRS.from_user_input(ds.crs);proj=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
            arr=[np.full((N,N),np.nan,np.float32) for _ in range(2)]
            for src,buf in zip([ds,dc],arr):
                native=src.read(1)
                for wrap in (0,-360,360):
                    xx,yy=(~src.transform)*proj.transform(lon+wrap,lat)
                    k=np.where(disk&(xx>=0)&(yy>=0)&(xx<src.width)&(yy<src.height))
                    val=native[yy[k].astype(int),xx[k].astype(int)];ok=(val!=src.nodata)&~np.isfinite(buf[k])
                    buf[k[0][ok],k[1][ok]]=val[ok]
        old,new=map(np.isfinite,arr)
        shown=observed(ch)
        if not fixed.exists():assert np.array_equal(new,shown)
        assert not (new&~shown).any()
        r["new_globe_samples_after_wrap"]=int((shown&~new).sum())
        previous=np.repeat(colors(arr[1],methane=True)[:,:,None],3,axis=2);previous[~new]=MISSING;previous[~disk]=BACKGROUND
        r['globe_old_only']=int((old&~new).sum());r['globe_adjusted_only']=int((new&~old).sum())
        before=np.repeat(colors(arr[0],methane=True)[:,:,None],3,axis=2);before[~old]=MISSING;before[~disk]=BACKGROUND
        diff=np.zeros_like(ch);diff[:]=MISSING;diff[~disk]=BACKGROUND;diff[old&new]=[147,147,147];diff[old&~new]=[238,145,61];diff[new&~old]=[69,153,210]
        img=Image.new('RGB',(1600,452),'white');d=ImageDraw.Draw(img)
        for j,(a,title) in enumerate([(before,'Original Phase 4 methane'),(previous,'Label-adjusted before longitude repair'),(ch,'Current methane view'),(diff,'Original vs pre-repair adjusted coverage')]):
            img.paste(Image.fromarray(a).resize((400,400)),(j*400,24));d.text((j*400+5,4),title,fill='black')
        d.text((5,430),'Right panel - Orange: original geometry only     Blue: adjusted geometry only     Light grey: measured in both.     Panel brightness is independently stretched.',fill='black')
        img.save(dest/(p+'_geometry.jpg'),quality=90)
    table(dest/'pair_findings.csv',results)
    page=(dest/'index.html').read_text(encoding='utf-8')
    for r in results:
        p=r['pair'];mark=f'<a href="{p}.jpg">'
        if r['geometry_variant']=='label-adjusted':
            page=page.replace(mark,f'<a href="{p}_geometry.jpg">Original vs adjusted projection</a> | '+mark)
    (dest/'index.html').write_text(page,encoding='utf-8')
if __name__=='__main__':compare()

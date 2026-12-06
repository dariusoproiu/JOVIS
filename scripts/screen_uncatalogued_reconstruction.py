"""Screen distributed tiles for RGB-to-methane reconstruction independently of vortex labels."""
from contextlib import ExitStack
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from rasterio.enums import Resampling
from audit_restored_reconstruction import ROOT,OUT,STAGE,DEST,audit,rows,table,chip,offset,layers_at,rebuild,masks,seam_review,translation

def run():
    review=ROOT/'data/image_review'
    findings={r['pair']:r for r in rows(OUT/'pair_audit.csv')}
    tilelog=[];seams=[]
    for gallery in rows(review/'observed_gallery/verification.csv'):
        p=gallery['pair']
        if findings[p]['status']=='hold_bright_tail':continue
        with ExitStack() as stack:
            op=lambda f:stack.enter_context(rasterio.open(f))
            rgb=op(ROOT/'data/phase4/products'/p/'observed_rgb_methane.tif');ch=rgb
            base=STAGE/'framelets'/p;original=STAGE/'products'/p/'methane_label_geometry.tif'
            if not original.is_file():base=OUT/'geometry_products'/p;original=base/'labelled_methane.tif'
            if not original.is_file() and '27M00022' in p:base=OUT/'geometry_pilot';original=base/'labelled_methane.tif'
            strips=[]
            if original.is_file():
                wrapped=DEST/(p+'.tif');ch=op(wrapped if wrapped.is_file() else original)
                c=CRS.from_user_input(ch.crs);tr=Transformer.from_crs(c.geodetic_crs,c,always_xy=True,force_over=True)
                period=(tr.transform(360,0)[0]-tr.transform(0,0)[0])/ch.transform.a
                for i,f in enumerate(sorted(base.glob('*/success')),1):
                    d=op(f.parent/'map.cub');x,y=(~ch.transform)*(d.transform.c,d.transform.f)
                    assert d.crs==ch.crs and np.allclose([x,y],np.rint([x,y]),rtol=0,atol=1e-5)
                    strips.append((i,d,round(x),round(y),period))
                x,y=int(gallery['native_x']),int(gallery['native_y'])
                layers=layers_at(strips,x,y,512);a,ids=rebuild(layers,512)
                ref=ch.read(1,window=rasterio.windows.Window(x,y,512,512),boundless=True,fill_value=ch.nodata)
                # Ignore out-of-grid strips at padded cutout edges.
                yy,xx=np.indices(a.shape);inside=(x+xx>=0)&(x+xx<ch.width)&(y+yy>=0)&(y+yy<ch.height)
                assert np.array_equal(np.where(np.isfinite(a[inside]),a[inside],ch.nodata),ref[inside]),p
                a[~inside]=np.nan;ids[~inside]=0
                for _,layer,_ in layers:layer[~inside]=np.nan
                details=seam_review(layers,ids,a,p+'_detail')
                seams.append(dict(pair=p,seam_test_pixels=details.get('seam_test_pixels',0),seam_before=details.get('seam_before',''),seam_after=details.get('seam_after',''),seam_improved=details.get('seam_improved',False)))
            # Systematic, bounded sample from nonoverlapping tiles. No use of labels or correlation scores to select tiles.
            h,w=ch.height//128,ch.width//128
            if min(h,w)<1:continue
            win=rasterio.windows.Window(0,0,128*w,128*h)
            def coarse(ds,band,cap):
                a=ds.read(band,window=win,out_shape=(h*4,w*4),resampling=Resampling.nearest)
                return ((a>=0)&(a<cap)).reshape(h,4,w,4).all(axis=(1,3))
            ok=coarse(ch,1,4000)
            for band in (2,3,4):ok&=coarse(rgb,band,30000)
            positions=np.argwhere(ok)
            for k in np.linspace(0,len(positions)-1,min(16,len(positions)),dtype=int):
                y,x=map(int,positions[k]*128)
                r=dict(pair=p,x=x,y=y,status='incomplete_range',strict_pixels=0,dx=0,dy=0)
                tilelog.append(r)
                a=chip(ch,x,y,1);channels=chip(rgb,x,y,[2,3,4])
                if a.min()<0 or a.max()>=4000 or channels.min()<0 or channels.max()>=30000:continue
                r['status']='alignment_unverified'
                if any((v:=offset(b,channels[1])) is None or v>2 for b in channels):continue
                mx,my=x,y
                v=offset(a,channels[1])
                if v is None or v>2:
                    if not strips:continue
                    shift=translation(ch,rgb,x,y)
                    if shift is None:continue
                    dx,dy=map(int,shift);mx,my=x-dx,y-dy
                    if mx<0 or my<0 or mx+128>ch.width or my+128>ch.height:continue
                    a=chip(ch,mx,my,1)
                    if a.min()<0 or a.max()>=4000:continue
                    v=offset(a,channels[1])
                    if v is None or v>2:continue
                    r.update(dx=dx,dy=dy)
                r['status']='alignment_pass_source_not_retained'
                if not strips:continue
                src,ids=rebuild(layers_at(strips,mx,my))
                assert np.array_equal(src,a),p
                obs=np.concatenate([a[None],channels]);strict,_=masks(obs,ids)
                r['strict_pixels']=int(strict.sum());r['status']='insufficient_interior'
                if strict.sum()>=1024:
                    r['status']='candidate_window'
                    np.savez_compressed(audit/'windows'/(p+f'_grid_{x}_{y}.npz'),observed=obs,valid_mask=strict)
    table(audit/'uncatalogued_screen.csv',tilelog);table(audit/'gallery_detail_seams.csv',seams)
    print(len(tilelog),'tiles screened;',sum(r['status']=='candidate_window' for r in tilelog),'candidates;',sum(r['seam_improved'] for r in seams),'improved detail views',flush=True)
if __name__=='__main__':run()

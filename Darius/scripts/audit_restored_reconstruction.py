"""Test restored catalogue windows and correct only independently supported strip joins for display."""
from contextlib import ExitStack
from collections import Counter,defaultdict
from pathlib import Path
import csv,json
import numpy as np
import rasterio
from rasterio.windows import Window
from pyproj import CRS,Transformer
from PIL import Image,ImageDraw
from assess_local_registration import locate
from build_checked_windows import offset
from check_pj14_mask_transfer import masks
from restore_periodic_methane import ROOT,DEST,OUT,STAGE,rows,table

audit=ROOT/'data/image_review/restored_window_review'
audit.mkdir(exist_ok=True)
for sub in ('seams','windows'):(audit/sub).mkdir(exist_ok=True)

def chip(ds,x,y,bands):
    return ds.read(bands,window=Window(x,y,128,128),boundless=True,fill_value=-32768).astype(np.float32)

def layers_at(strips,x,y,size=128):
    layers=[]
    for frame,d,origin,top,period in strips:
        arr=np.full((size,size),np.nan,np.float32)
        direct=np.zeros(arr.shape,bool)
        for turn in (0,-1,1):
            left=round(origin+turn*period)
            l,t=max(left,x),max(top,y);r,b=min(left+d.width,x+size),min(top+d.height,y+size)
            if l>=r or t>=b:continue
            v=d.read(1,window=Window(l-left,t-top,r-l,b-t))
            sl=np.s_[t-y:b-y,l-x:r-x];ok=(v>=0)&(v<32760)
            if turn:ok &= ~direct[sl]
            else:direct[sl]=ok
            arr[sl][ok]=v[ok]
        if np.isfinite(arr).any():layers.append((frame,arr,direct))
    return layers

def rebuild(layers,size=128):
    ch=np.full((size,size),np.nan,np.float32);ids=np.zeros(ch.shape,np.int16)
    for direct in [False,True]:
        for frame,a,original in layers:
            v=np.isfinite(a)&(original==direct)
            ch[v]=a[v];ids[v]=frame
    return ch,ids

def seam_review(layers,ids,ch,name):
    # Compare a constant strip offset on disjoint 16-pixel blocks within this cutout.
    equations=[];targets=[];held=[];yy,xx=np.indices(ch.shape)
    for i,(_,a,_) in enumerate(layers):
        for j,(_,b,_) in enumerate(layers[:i]):
            valid=(a>=0)&(a<4000)&(b>=0)&(b<4000)
            checker=(xx//16+yy//16)%2==0
            train=valid&checker;test=valid&~checker
            if min(train.sum(),test.sum())<75:continue
            eq=np.zeros(len(layers));eq[i]=1;eq[j]=-1
            equations.append(eq);targets.append(np.median(a[train]-b[train]))
            held.append((i,j,a[test]-b[test]))
    if not held:return {}
    shifts=np.linalg.lstsq(equations,targets,rcond=None)[0]
    old=np.concatenate([abs(v) for i,j,v in held])
    new=np.concatenate([abs(v-shifts[i]+shifts[j]) for i,j,v in held])
    passed=all(np.mean(abs(v-shifts[i]+shifts[j]))<np.mean(abs(v)) for i,j,v in held)
    passed=bool(passed and np.median(new)<np.median(old))
    if passed:
        adjusted=ch.copy()
        for (frame,_,_),s in zip(layers,shifts):adjusted[ids==frame]-=s
        good=np.isfinite(ch)&(ch>=0)&(ch<4000)
        lo,hi=np.percentile(ch[good],[1,99])
        display=max(256,ch.shape[0]);im=Image.new('RGB',(display*2,display+24),'white');draw=ImageDraw.Draw(im)
        for k,arr in enumerate([ch,adjusted]):
            pix=np.uint8(np.nan_to_num(np.clip((arr-lo)/max(1,hi-lo),0,1))*255)
            rgb=np.repeat(pix[:,:,None],3,axis=2);rgb[~good]=[53,62,73]
            im.paste(Image.fromarray(rgb).resize((display,display),Image.Resampling.NEAREST),(display*k,24))
            draw.text((display*k+6,5),['Measured methane','Seam-adjusted display'][k],fill='black')
        im.save(audit/'seams'/(name+'.png'))
    return dict(seam_test_pixels=len(old),seam_before=float(np.median(old)),seam_after=float(np.median(new)),seam_improved=passed)

def translation(ch,green,x,y,read=chip):
    shifts=[]
    for dx,dy in [(-144,0),(144,0),(0,-144),(0,144),(-144,-144),(144,144),(-144,144),(144,-144)]:
        a=read(ch,x+dx,y+dy,1);b=read(green,x+dx,y+dy,3)
        if a.min()<0 or a.max()>=4000 or b.min()<0 or b.max()>=30000:continue
        f,r=locate(a,b),locate(b,a)
        if f is not None and r is not None and np.linalg.norm(f[0]+r[0])<=1.5:
            shifts.append(((dx,dy),(f[0]-r[0])/2))
    if len(shifts)<3:return None
    center=np.median([v for _,v in shifts],axis=0)
    agree=[(p,v) for p,v in shifts if np.linalg.norm(v-center)<=2]
    if len(agree)<3:return None
    from scipy.spatial import ConvexHull,QhullError
    try:hull=ConvexHull([p for p,_ in agree])
    except QhullError:return None
    if max(hull.equations[:,-1])>1e-6:return None
    return np.rint(np.median([v for _,v in agree],axis=0)).astype(int)

def run():
    catalog={(r['pair'],r['catalog_index']):r for r in rows(ROOT/'phase5_vortex_product_matches.csv')}
    splits={r['orbit']:r['split'] for r in rows(ROOT/'phase5_dataset_manifest.csv')}
    groups=defaultdict(list)
    for r in rows(DEST/'changed_catalogue_footprints.csv'):
        if float(r['before'])<.95<=float(r['after']):groups[r['pair']].append(catalog[r['pair'],r['index']])
    results=[]
    for p,targets in groups.items():
        base=STAGE/'framelets'/p
        if not base.exists():base=OUT/'geometry_products'/p
        if not base.exists() and '27M00022' in p:base=OUT/'geometry_pilot'
        with ExitStack() as stack:
            op=lambda f:stack.enter_context(rasterio.open(f))
            ds=op(DEST/(p+'.tif'));rgb=op(ROOT/'data/phase4/products'/p/'observed_rgb_methane.tif')
            crs=CRS.from_user_input(ds.crs)
            tr=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
            period=(tr.transform(360,0)[0]-tr.transform(0,0)[0])/ds.transform.a;strips=[]
            for i,f in enumerate(sorted(base.glob('*/success')),1):
                d=op(f.parent/'map.cub');x,y=(~ds.transform)*(d.transform.c,d.transform.f)
                assert d.crs==ds.crs and np.allclose([x,y],np.rint([x,y]),rtol=0,atol=1e-5)
                strips.append((i,d,round(x),round(y),period))
            assert strips
            for t in targets:
                x,y=int(t['column'])-64,int(t['row'])-64;idx=t['catalog_index'];name=p+'_'+idx
                r=dict(pair=p,index=idx,split=splits[t['orbit']],x=x,y=y,dx=0,dy=0,status='incomplete_window',strict_pixels=0,ellipse_strict_fraction=0,seam_test_pixels=0,seam_before='',seam_after='',seam_improved=False)
                results.append(r)
                if x<0 or y<0 or x+128>ds.width or y+128>ds.height:continue
                layers=layers_at(strips,x,y);a,ids=rebuild(layers)
                ref=chip(ds,x,y,1)
                assert np.array_equal(np.where(np.isfinite(a),a,-32768),ref),name
                r.update(seam_review(layers,ids,a,name))
                channels=chip(rgb,x,y,[2,3,4])
                if ref.min()<0 or ref.max()>=4000 or channels.min()<0 or channels.max()>=30000:continue
                r['status']='rgb_alignment_unverified'
                if any((v:=offset(b,channels[1])) is None or v>2 for b in channels):continue
                r['status']='methane_alignment_unverified'
                v=offset(a,channels[1])
                if v is None or v>2:
                    shift=translation(ds,rgb,x,y)
                    if shift is None:continue
                    dx,dy=map(int,shift)
                    if x-dx<0 or y-dy<0 or x-dx+128>ds.width or y-dy+128>ds.height:continue
                    a,ids=rebuild(layers_at(strips,x-dx,y-dy))
                    if not np.isfinite(a).all() or a.max()>=4000:continue
                    assert np.array_equal(a,chip(ds,x-dx,y-dy,1))
                    v=offset(a,channels[1])
                    if v is None or v>2:continue
                    r.update(dx=dx,dy=dy)
                obs=np.concatenate([a[None],channels]);strict,_=masks(obs,ids)
                r['strict_pixels']=int(strict.sum());r['status']='too_few_interior_pixels'
                if strict.sum()<1024:continue
                rx,ry=float(t['ellipse_radius_columns']),float(t['ellipse_radius_rows'])
                yy,xx=np.mgrid[-64:64,-64:64];roi=(xx/rx)**2+(yy/ry)**2<=1
                Y,X=np.ogrid[-int(np.ceil(ry)):int(np.ceil(ry))+1,-int(np.ceil(rx)):int(np.ceil(rx))+1]
                r['ellipse_strict_fraction']=float((strict&roi).sum()/(((X/rx)**2+(Y/ry)**2<=1).sum()))
                r['status']='candidate_window'
                np.savez_compressed(audit/'windows'/(name+'.npz'),observed=obs,valid_mask=strict,vortex_mask=roi&strict)
        print(p,flush=True)
    table(audit/'window_audit.csv',results)
    print(Counter(r['status'] for r in results),Counter(r['split'] for r in results if r['status']=='candidate_window'))
if __name__=='__main__':run()

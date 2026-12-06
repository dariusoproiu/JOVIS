"""Spot-check one catalogue target per acquired pair on a common local grid using actual native samples."""
import csv,json,re,ast,sys
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import numpy as np,spiceypy as sp
from scipy import ndimage
from scipy.signal import correlate
from trace_catalogued_camera_centres import ROOT,out,rows,save,keywords
# Project registration routines from validate_spatial_controls and assess_local_registration.
MARGIN=32
def highpass(a):
    a=a.astype(float)
    detail=ndimage.gaussian_filter(a,1.5)-ndimage.gaussian_filter(a,8)
    lo,hi=np.percentile(detail,[1,99])
    return np.clip(detail,lo,hi)

def locate(template_image,search_image):
    t=highpass(template_image)[MARGIN:-MARGIN,MARGIN:-MARGIN]
    t-=t.mean()
    s=highpass(search_image)
    def conv(a,b):
        return correlate(a,b,mode="valid",method="fft")
    ones=np.ones_like(t)
    var=conv(s*s,ones)-conv(s,ones)**2/t.size
    surface=abs(conv(s,t))/np.sqrt(np.maximum(var*(t*t).sum(),1e-9))
    y,x=np.unravel_index(surface.argmax(),surface.shape)
    peak=float(surface[y,x])
    rivals=surface.copy()
    rivals[max(0,y-6):y+7,max(0,x-6):x+7]=0
    if peak<.45 or peak-rivals.max()<.06 or max(abs(x-MARGIN),abs(y-MARGIN))>=30:return None
    # Estimate the peak between pixels from its local curvature.
    def sub(a,b,c):
        denom=2*(a-2*b+c)
        return np.clip((a-c)/denom,-.5,.5) if denom < -1e-9 else 0.
    return np.array([x-MARGIN+sub(surface[y,x-1],peak,surface[y,x+1]),y-MARGIN+sub(surface[y-1,x],peak,surface[y+1,x])]),peak

base=out/'native_collection'
@lru_cache(maxsize=32)
def observation(pid):
    r=inventory[pid]; label=ROOT/r['label'];h=keywords(label);rawtext=label.read_text()
    bands=re.findall(r'(BLUE|GREEN|RED|METHANE)',h['FILTER_NAME']);w=int(h['LINE_SAMPLES']);lines=int(h['LINES'])
    img=np.memmap(ROOT/r['image'],dtype='>u2',mode='r',shape=(lines,w))
    et=sp.scs2e(-61,h['SPACECRAFT_CLOCK_START_COUNT'].strip('"'))+.06188+float(h['EXPOSURE_DURATION'].split()[0])/2000
    dt=float(h['INTERFRAME_DELAY'].split()[0])+.001
    frames=[]
    for n in range(lines//(128*len(bands))):
        t=et+n*dt
        frames.append((sp.spkpos('JUNO',t,'IAU_JUPITER','NONE','JUPITER')[0],sp.pxform('IAU_JUPITER','JUNO_JUNOCAM',t)))
    cy={}
    for b in bands:
        key='INS-6150'+str({'BLUE':1,'GREEN':2,'RED':3,'METHANE':4}[b])+'_DISTORTION_Y'
        m=re.search(key+r'\s*=\s*(-?[\d.]+)',rawtext);cy[b]=float(m[1]) if m else sp.gdpool(key,0,1)[0]
    return img,bands,cy,frames
def detector(v):
    xy=v[...,:2]*(10.95637/.0074)/v[...,2,None];r2=np.sum(xy*xy,axis=-1)
    return xy*(1-5.9624209455667325e-8*r2+2.7381910042256151e-14*r2*r2)[...,None]
def rectify(ob,pos,centre):
    img,bands,cy,frames=ob
    layer={b:np.zeros((128,128),np.float32) for b in bands}
    score={b:np.full((128,128),-1.) for b in bands}
    ids={b:np.zeros((128,128),np.int16) for b in bands}
    for n,(sc,rot) in enumerate(frames):
        axis=rot@(centre-sc)
        if axis[2]<=0:continue
        xy=detector(axis)
        if abs(xy[0])>1400 or min(abs(xy[1]+cy[b]-64) for b in bands)>350:continue
        xyz=(pos-sc)@rot.T
        uv=detector(xyz);x=uv[:,:,0]+814.21
        for ib,b in enumerate(bands):
            y=uv[:,:,1]+cy[b]
            d=np.minimum.reduce([y-4,123-y,x-24,img.shape[1]-25-x])
            mask=(xyz[:,:,2]>0)&(d>0)&(d>score[b])
            if not mask.any():continue
            a=img[(n*len(bands)+ib)*128:(n*len(bands)+ib+1)*128]
            X=x[mask];Y=y[mask];ix=X.astype(int);iy=Y.astype(int)
            vals=np.array([a[iy,ix],a[iy,ix+1],a[iy+1,ix],a[iy+1,ix+1]])
            ok=((vals>0)&(vals<(4000 if b=='METHANE' else 30000))).all(0)
            inds=np.where(mask);inds=tuple(i[ok] for i in inds)
            if not len(inds[0]):continue
            X=X[ok]-ix[ok];Y=Y[ok]-iy[ok];v=vals[:,ok]
            layer[b][inds]=(1-Y)*((1-X)*v[0]+X*v[1])+Y*((1-X)*v[2]+X*v[3])
            ids[b][inds]=n+1;score[b][inds]=d[inds]
    return layer,ids
def run():
    global inventory
    correction='--independent-controls' in sys.argv
    pilot='--pilot' in sys.argv
    inventory={r['pid']:r for r in rows(base/('labels.csv' if pilot else 'downloaded.csv'))}
    k=ROOT/'data/isisdata';j=k/'juno/kernels';b=k/'base/kernels'
    for f in [b/'lsk/naif0012.tls',b/'pck/pck00009.tpc',b/'spk/de405.bsp',b/'spk/jup310.bsp',max((j/'sclk').glob('*.tsc')),max((j/'fk').glob('*.tf')),j/'ik/juno_junocam_v03.ti',*sorted((out/'camera_kernels').glob('*.bsp')),*sorted((out/'camera_kernels').glob('*.bc'))]:sp.furnsh(str(f))
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    accessible={pid for pid,r in inventory.items() if (ROOT/r['image']).is_file()} if pilot else set()
    best={}
    for r in rows(base/('predicted_centre_samples.csv' if pilot else 'camera_centre_samples.csv')):
        if pilot and (r['methane'] not in accessible or r['rgb'] not in accessible):continue
        diam=float(r['min_estimated_diameter_px'])
        if diam<8:continue
        key=(r['methane'],r['rgb'])
        points=[ast.literal_eval(r['methane_xy']),*json.loads(r['rgb_samples']).values()]
        edge=min(min(y%128,127-y%128,x,1647-x) for x,y in points)
        rank=(edge<24,abs(np.log(diam/32)),-edge,int(r['catalog_index']))
        if key not in best or rank<best[key][0]:best[key]=(rank,r)
    if correction:
        previous=rows(base/'local_registration_examples.csv')
        to_retry={(r['methane'],r['rgb']) for r in previous if r['methane_green'] and float(r['methane_green'])>2}
        best={k:v for k,v in best.items() if k in to_retry}
    res=[];dst=base/'registered_examples';dst.mkdir(exist_ok=True)
    for (m,c),(_,r) in (sorted(best.items())[:5] if pilot else sorted(best.items())):
        i=int(r['catalog_index']);e=cat[i];lat=np.deg2rad(float(e['lat']));lon=np.deg2rad(float(e['lon']))
        centre=sp.pgrrec('JUPITER',lon,lat,0,71492.,1-66854/71492)
        rgb=observation(c);ch=observation(m)
        line_m=ast.literal_eval(r['methane_xy'])[1];line_g=json.loads(r['rgb_samples'])['GREEN'][1]
        scale=max(np.linalg.norm(centre-ob[3][line//(128*len(ob[1]))][0]) for ob,line in [(rgb,line_g),(ch,line_m)])/(10.95637/.0074)
        yy,xx=np.mgrid[-64:64,-64:64];f2=(66854/71492)**2;den=1-(1-f2)*np.sin(lat)**2
        def coordinates(dx,dy):
            la=lat-(yy+dy)*scale/(71492*f2/den**1.5);lo=lon-(xx+dx)*scale/(71492*np.cos(lat)/np.sqrt(den))
            if np.max(np.abs(la))>=np.pi/2:return None
            rad=71492/np.sqrt(1-(1-f2)*np.sin(la)**2)
            return np.stack([rad*np.cos(la)*np.cos(lo),-rad*np.cos(la)*np.sin(lo),rad*f2*np.sin(la)],axis=-1)
        pos=coordinates(0,0)
        if pos is None:continue
        a,id1=rectify(rgb,pos,centre);h,id2=rectify(ch,pos,centre);a.update(h);id1.update(id2)
        record=dict(methane=m,rgb=c,catalog_index=i,km_per_pixel=scale,status='incomplete_window',registration_window_px=0,valid_pixels=0,usable_vortex_fraction='',red_green='',blue_green='',methane_green='',file='')
        res.append(record)
        if correction:
            from scipy.spatial import ConvexHull,QhullError
            record.update(status='no_independent_shift',n_controls=0,dx=0,dy=0)
            shifts=[];locations=[]
            for cx,cy in ((u,v) for u in (-160,0,160) for v in (-160,0,160) if u or v):
                patch=coordinates(cx,cy)
                if patch is None:continue
                cc=patch[64,64];g,gi=rectify(rgb,patch,cc);mdata,mi=rectify(ch,patch,cc)
                if (gi['GREEN']==0).any() or (mi['METHANE']==0).any():continue
                f=locate(mdata['METHANE'],g['GREEN']);rev=locate(g['GREEN'],mdata['METHANE'])
                if f is None or rev is None or np.linalg.norm(f[0]+rev[0])>1.5:continue
                locations.append((cx,cy));shifts.append((f[0]-rev[0])/2)
            record['n_controls']=len(shifts)
            if len(shifts)<4:continue
            xy=np.asarray(locations);vals=np.asarray(shifts)
            try:
                if np.any(ConvexHull(xy).equations[:,-1]>1.e-6):continue
            except QhullError:continue
            # Local affine fit with leave-one-out error on independent control windows.
            design=np.column_stack([np.ones(len(xy)),xy/160])
            if np.linalg.matrix_rank(design)<3:continue
            if any(np.linalg.matrix_rank(np.delete(design,j,0))<3 for j in range(len(xy))):continue
            loo=[np.linalg.norm(design[j]@np.linalg.lstsq(np.delete(design,j,0),np.delete(vals,j,0),rcond=None)[0]-vals[j]) for j in range(len(xy))]
            if max(loo)>2:continue
            dx,dy=np.rint(np.linalg.lstsq(design,vals,rcond=None)[0][0]).astype(int)
            shifted=coordinates(-dx,-dy)
            if shifted is None:continue
            h,id2=rectify(ch,shifted,shifted[64,64]);a.update(h);id1.update(id2)
            record.update(dx=int(dx),dy=int(dy),status='shifted_window_incomplete')
        valid_all=np.logical_and.reduce([z>0 for z in id1.values()])
        match=None
        for margin in (0,16):
            sl=np.s_[margin:128-margin,margin:128-margin]
            if valid_all[sl].all():
                match=sl;record['registration_window_px']=128-2*margin;break
        if match is None:continue
        record['status']='alignment_unverified'
        for band in ('RED','BLUE','METHANE'):
            left=locate(a[band][match],a['GREEN'][match]);right=locate(a['GREEN'][match],a[band][match])
            if left is None or right is None or np.linalg.norm(left[0]+right[0])>1.5:break
            delta=float(np.linalg.norm((left[0]-right[0])/2));record[band.lower()+'_green']=round(delta,4)
            if delta>2:break
        else:
            order=('METHANE','RED','GREEN','BLUE')
            obs=np.stack([a[b] for b in order]);frames=np.stack([id1[b] for b in order])
            # Retain the dominant methane strip and remove seams in every channel.
            interior=valid_all&np.all(ndimage.minimum_filter(frames,size=(1,9,9))==ndimage.maximum_filter(frames,size=(1,9,9)),axis=0)
            if not interior.any():continue
            dom=np.bincount(frames[0,interior]).argmax();valid=interior&(frames[0]==dom)
            for band in obs:
                residual=band-ndimage.median_filter(band,7)
                if not valid.any():break
                mad=max(1.,1.4826*np.median(abs(residual[valid]-np.median(residual[valid]))))
                valid&=~ndimage.binary_dilation(abs(residual)>4*mad,iterations=3)
            record['valid_pixels']=int(valid.sum())
            if valid.sum()<1024:
                record['status']='insufficient_strip_interior';continue
            angle=np.deg2rad(float(e['angle']));rx=float(e['rx'])*7000/384/scale;ry=float(e['ry'])*7000/384/scale
            def ellipse(x,y):
                return ((x*np.cos(angle)-y*np.sin(angle))/rx)**2+((x*np.sin(angle)+y*np.cos(angle))/ry)**2<=1
            roi=ellipse(xx,yy)
            # For truncated labels report only a lower bound on missing support via explicit full raster.
            radius=int(np.ceil(max(rx,ry)))
            Y,X=np.ogrid[-radius:radius+1,-radius:radius+1]
            total=int(ellipse(X,Y).sum())
            record['usable_vortex_fraction']=round(float((valid&roi).sum()/max(1,total)),5)
            record['status']='local_registration_pass';record['file']=f'registered_examples/{m}__{c}_{i}.npz'
            np.savez_compressed(base/record['file'],observed=obs,source_frames=frames,valid_mask=valid,vortex_mask=roi&valid)
    save(base/('pilot_registration.csv' if pilot else 'independent_registration_examples.csv' if correction else 'local_registration_examples.csv'),res);print(Counter(r['status'] for r in res),flush=True)
if __name__=='__main__':run()

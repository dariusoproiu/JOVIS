"""Prospective native-grid mask check on the previously named PJ14 observation."""
import json
import numpy as np
import rasterio
from scipy.ndimage import maximum_filter, minimum_filter, median_filter, binary_dilation
from build_checked_windows import offset
from investigate_framelet_repeatability import ROOT,STAGE,dest,narrow
from collections import Counter

def masks(obs,ids):
    interior=(ids>0)&(minimum_filter(ids,9)==maximum_filter(ids,9))
    if not interior.any():return interior,interior
    common=np.bincount(ids[interior]).argmax()
    strict=interior&(ids==common)
    def residual(b,m):
        d=b-median_filter(b,7)
        scale=max(1.,1.4826*np.median(abs(d[m]-np.median(d[m])))) if m.any() else 1.
        return d/scale
    for b in obs:
        strict&=~binary_dilation(abs(residual(b,strict))>4,iterations=3)
    m=interior&~binary_dilation(abs(residual(obs[0],interior))>4,iterations=3)
    z=np.array([residual(b,m) for b in obs[1:]])
    out=np.zeros_like(m)
    for i in range(3):
        other=np.delete(z,i,axis=0)
        pos=np.any([maximum_filter(k,5)>2 for k in other],axis=0)
        neg=np.any([maximum_filter(-k,5)>2 for k in other],axis=0)
        out|=(abs(z[i])>4)&~np.where(z[i]>0,pos,neg)
    return strict,m&~binary_dilation(out,iterations=3)

def run(folder, warped=False):
    from assess_local_registration import local_prediction
    from revise_observed_corpus import rows
    from scipy.ndimage import map_coordinates
    from scipy.interpolate import RegularGridInterpolator
    status=json.loads((STAGE/"alignment_status"/(folder.name+".json")).read_text())
    files=list((STAGE/status["run"]).glob("*controls.csv"))
    controls=[]
    for f in files:
        for row in rows(f):
            x,y,dx,dy=[float(row[k]) for k in ("x","y","dx","dy")]
            controls.append((x,y,dict(x=x+dx,y=y+dy,dx=dx,dy=dy)))

    counts=Counter()
    verified=[]
    with rasterio.open(STAGE/'products'/folder.name/'methane_label_geometry.tif') as ref,rasterio.open(ROOT/'data/phase4/products'/folder.name/'observed_rgb_methane.tif') as rgb:
        assert ref.shape==rgb.shape and ref.transform.almost_equals(rgb.transform) and ref.crs==rgb.crs
        ch=ref.read(1); ids=np.zeros(ref.shape,np.int16)
        alt=np.full(ref.shape,np.nan,np.float32); alt_id=np.zeros_like(ids)
        primary=np.full_like(alt,np.nan)
        for i,f in enumerate(sorted(folder.glob('*/success')),1):
            with rasterio.open(f.parent/'map.cub') as ds:
                x,y=(~ref.transform)*(ds.transform.c,ds.transform.f)
                assert np.allclose([x,y],np.rint([x,y]),rtol=0,atol=1e-5) and ds.crs==ref.crs and np.allclose(ds.res,ref.res)
                x,y=round(x),round(y);l,t=max(0,x),max(0,y);r,b=min(ref.width,x+ds.width),min(ref.height,y+ds.height)
                if r<=l or b<=t:continue
                v=ds.read(1,window=((t-y,b-y),(l-x,r-x)));ok=(v>=0)&(v<32760);sl=np.s_[t:b,l:r]
                alt[sl][ok]=primary[sl][ok];alt_id[sl][ok]=ids[sl][ok]
                primary[sl][ok]=v[ok];ids[sl][ok]=i
        for y in range(0,ref.height-127,128):
            for x in range(0,ref.width-127,128):
                sl=np.s_[y:y+128,x:x+128];a=ch[sl];counts['grid_tiles']+=1
                if a.min()<0 or a.max()>=4000:continue
                channels=rgb.read([2,3,4],window=((y,y+128),(x,x+128)))
                if channels.min()<0 or channels.max()>=30000:continue
                counts['complete_in_range']+=1
                local_ids=ids[sl];other_ids=alt_id[sl];first=primary[sl];second=alt[sl]
                if warped:
                    training=[c for X,Y,c in controls if abs(X-(x+63.5))>160 or abs(Y-(y+63.5))>160]
                    if len(training)<6:continue
                    grid=np.linspace(0,127,9);field=[]
                    for j in grid:
                        for i in grid:
                            v=local_prediction(np.array([x+i,y+j]),training)
                            if v is None:break
                            field.append(v)
                        if v is None:break
                    if len(field)!=81:continue
                    yy,xx=np.mgrid[:128,:128]
                    delta=RegularGridInterpolator((grid,grid),np.array(field).reshape(9,9,2))((yy,xx))
                    co=[y+yy-delta[:,:,1],x+xx-delta[:,:,0]]
                    def warp(arr,order=1):return map_coordinates(arr,co,order=order,prefilter=False,mode='constant',cval=0)
                    a=warp(ch.astype(np.float32))
                    if a.min()<0 or a.max()>=4000:continue
                    counts['withheld_field_supported']+=1
                    first=warp(primary);second=warp(alt)
                    local_ids=warp(ids,0);other_ids=warp(alt_id,0)
                    iy,ix=[np.floor(k).astype(int) for k in co]
                    for sy in (0,1):
                        for sx in (0,1):
                            first=np.where(ids[iy+sy,ix+sx]==local_ids,first,np.nan)
                            second=np.where(alt_id[iy+sy,ix+sx]==other_ids,second,np.nan)
                obs=np.concatenate([a[None],channels]).astype(np.float32)
                if any((v:=offset(b,obs[2])) is None or v>2 for b in [obs[0],obs[1],obs[3]]):continue
                counts['four_band_registration_pass']+=1
                if not np.allclose(warp(primary) if warped else first,a,atol=.02,rtol=0):continue
                counts['source_reproduced']+=1
                strict,diag=masks(obs,local_ids)
                if warped:
                    patchdir=dest/'fresh_tiles';patchdir.mkdir(exist_ok=True)
                    name=folder.name+'_'+str(x)+'_'+str(y)+'.npz'
                    np.savez_compressed(patchdir/name,observed=obs,strict=strict,diagnostic=diag)
                    verified.append(dict(pair=folder.name,x=x,y=y,strict_pixels=int(strict.sum()),file=name))
                tt=np.zeros_like(strict);rr=tt.copy()
                for frame in np.unique(local_ids):
                    for altframe in np.unique(other_ids[local_ids==frame]):
                        if not altframe or not frame:continue
                        aa=np.where(local_ids==frame,first,np.nan);bb=np.where(other_ids==altframe,second,np.nan)
                        test,rep=narrow(aa,bb);tt|=test;rr|=rep
                for group,m in [('released',strict),('disagreement',diag&~strict)]:
                    counts[group+'_pixels']+=int(m.sum());counts[group+'_tested']+=int((m&tt).sum());counts[group+'_repeat']+=int((m&rr).sum())
    (dest/(folder.name+('_withheld_registration.json' if warped else '_registration.json'))).write_text(json.dumps(dict(counts),indent=2))
    if verified:(dest/(folder.name+'_fresh_tiles.json')).write_text(json.dumps(verified,indent=2))
    print(folder.name,dict(counts),flush=True)
    return counts

if __name__=='__main__':
    import sys,csv,re
    if sys.argv[1:]==['withheld']:
        total=Counter()
        for name in [next((STAGE/'framelets').glob('*14M00015*')).name]+json.loads((dest/'remaining_observations.json').read_text()):
            total.update(run(STAGE/'framelets'/name,True))
        (dest/'withheld_totals.json').write_text(json.dumps(dict(total),indent=2))
    elif sys.argv[1:]!=['remaining']:
        run(next((STAGE/'framelets').glob('*14M00015*')))
    else:
        with (ROOT/'data/phase6_checked_experiment/manifest.csv').open() as f:
            used={int(r['orbit']) for r in csv.DictReader(f)}
        fresh=[p for p in sorted((STAGE/'framelets').glob('*')) if p.is_dir() and int(re.search(r'_(\d+)M',p.name)[1]) not in used|{14}]
        plan=[p.name for p in fresh]
        planfile=dest/'remaining_observations.json'
        if planfile.exists():assert json.loads(planfile.read_text())==plan
        else:planfile.write_text(json.dumps(plan,indent=2))
        total=Counter()
        for p in fresh:total.update(run(p))
        (dest/'remaining_totals.json').write_text(json.dumps(dict(total),indent=2))
        print('Total',total)

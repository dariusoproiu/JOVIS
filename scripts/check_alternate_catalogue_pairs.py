"""Check locally mapped alternate RGB exposures at catalogue positions on the methane grid."""
import json
from collections import defaultdict,Counter
from contextlib import ExitStack
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from check_catalogue_centres import ROOT,OUT,STAGE,DEST,rows,table,offset,layers_at,rebuild,masks
from audit_phase5_label_coverage import planetographic_to_planetocentric

def run():
    index=ROOT/'data/phase5/annotation_first';out=index/'alternate_checks'
    (out/'windows').mkdir(parents=True,exist_ok=True)
    catalog=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    split={r['orbit']:r['split'] for r in rows(ROOT/'phase5_dataset_manifest.csv')}
    by_m={};by_c=defaultdict(list)
    for p in rows(ROOT/'phase4b_final_manifest.csv'):
        if p['usable_for_phase5']=='true':
            by_m[p['methane_rdr_pid']]=p;by_c[p['rgb_rdr_pid']].append(p)
    groups=defaultdict(list)
    for r in rows(index/'alternate_observation_candidates.csv'):groups[r['methane'],r['rgb']].append(r)
    results=[]
    for (mid,cid),rr in groups.items():
        p=by_m[mid]['pair'];base=STAGE/'framelets'/p;original=STAGE/'products'/p/'methane_label_geometry.tif'
        if not original.exists():base=OUT/'geometry_products'/p;original=base/'labelled_methane.tif'
        if not original.exists() and '27M00022' in p:base=OUT/'geometry_pilot';original=base/'labelled_methane.tif'
        with ExitStack() as stack:
            op=lambda f:stack.enter_context(rasterio.open(f))
            ds=op(next((f for f in [DEST/(p+'.tif'),original] if f.exists()),by_m[mid]['product']))
            methane=ds.read(1);crs=CRS.from_user_input(ds.crs);geo=crs.geodetic_crs;proj=Transformer.from_crs(geo,crs,always_xy=True,force_over=True)
            inv=Transformer.from_crs(crs,geo,always_xy=True,force_over=True);period=(proj.transform(360,0)[0]-proj.transform(0,0)[0])/ds.res[0]
            strips=[]
            if original.exists():
                for i,f in enumerate(sorted(base.glob('*/success')),1):
                    d=op(f.parent/'map.cub');ox,oy=(~ds.transform)*(d.transform.c,d.transform.f)
                    assert d.crs==ds.crs and np.allclose(d.res,ds.res) and np.allclose([ox,oy],np.rint([ox,oy]),atol=1e-5,rtol=0)
                    strips.append((i,d,round(ox),round(oy),period))
            sources=[]
            for other in by_c[cid]:
                d=op(other['product']);cs=CRS.from_user_input(d.crs)
                sources.append((d,Transformer.from_crs(cs.geodetic_crs,cs,always_xy=True,force_over=True),d.read([2,3,4])))
            def rgb_at(x,y):
                yy,xx=np.mgrid[y:y+128,x:x+128];X,Y=ds.transform*(xx+.5,yy+.5);longitude,latitude=inv.transform(X,Y)
                rgb=np.full((3,128,128),np.nan,np.float32)
                for d,tr,raw in sources:
                    for wrap in (0,-360,360):
                        c,b=(~d.transform)*tr.transform(longitude+wrap,latitude)
                        ii=np.where((c>=0)&(c<d.width)&(b>=0)&(b<d.height)&~np.isfinite(rgb[0]))
                        vals=raw[:,b[ii].astype(int),c[ii].astype(int)];ok=((vals>=0)&(vals<30000)).all(0)
                        rgb[:,ii[0][ok],ii[1][ok]]=vals[:,ok]
                return rgb
            for r in rr:
                idx=r['catalog_index'];e=catalog[int(idx)];lon=(-float(e['lon'])+180)%360-180;lat=float(planetographic_to_planetocentric(np.array(float(e['lat']))))
                z=dict(catalog_index=idx,pair=mid+'__'+cid,split=split.get(r['orbit'],'unassigned'),methane_parent=p,seconds=r['gap_seconds'],x='',y='',status='incomplete_window',strict_pixels=0,file='',dx=0,dy=0)
                results.append(z)
                for turn in (0,360,-360):
                    cx,cy=(~ds.transform)*proj.transform(lon+turn,lat)
                    if not np.isfinite((cx,cy)).all():continue
                    x,y=int(np.floor(cx))-64,int(np.floor(cy))-64
                    if min(x,y)<0 or x+128>ds.width or y+128>ds.height:continue
                    a=methane[y:y+128,x:x+128].astype('float32')
                    if a.min()<0 or a.max()>=4000:continue
                    rgb=rgb_at(x,y)
                    if not np.isfinite(rgb).all():continue
                    z.update(x=x,y=y,status='rgb_unverified')
                    if any((v:=offset(b,rgb[1])) is None or v>2 for b in rgb):break
                    z['status']='methane_unverified'
                    v=offset(a,rgb[1])
                    mx,my=x,y
                    if v is None or v>2:
                        if not strips:break
                        from audit_restored_reconstruction import translation
                        def read(_,X,Y,band):
                            if X<0 or Y<0 or X+128>ds.width or Y+128>ds.height:return np.full((128,128),-32768,np.float32)
                            if band==1:return methane[Y:Y+128,X:X+128].astype(np.float32)
                            return np.nan_to_num(rgb_at(X,Y)[1],nan=-32768)
                        shift=translation(None,None,x,y,read)
                        if shift is None:break
                        dx,dy=map(int,shift);mx,my=x-dx,y-dy
                        a=read(None,mx,my,1)
                        if a.min()<0 or a.max()>=4000:break
                        v=offset(a,rgb[1])
                        if v is None or v>2:break
                        z.update(dx=dx,dy=dy)
                    z['status']='requires_source_framelets'
                    if not strips:break
                    ch,ids=rebuild(layers_at(strips,mx,my));assert np.array_equal(ch,a)
                    obs=np.concatenate([a[None],rgb]);strict,_=masks(obs,ids);z['strict_pixels']=int(strict.sum());z['status']='insufficient_interior'
                    if strict.sum()>=1024:
                        name=z['pair']+'_'+idx+'.npz';np.savez_compressed(out/'windows'/name,observed=obs,valid_mask=strict)
                        z.update(status='checked_alternate',file=name)
                    break
    table(out/'all_windows.csv',results);print(Counter(r['status'] for r in results))
if __name__=='__main__':run()

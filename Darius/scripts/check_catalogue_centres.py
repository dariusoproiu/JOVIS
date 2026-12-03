"""Apply the source and alignment checks to catalogue-centred windows in every calibrated pair."""
import json,re
from collections import defaultdict,Counter
from contextlib import ExitStack
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from audit_restored_reconstruction import ROOT,OUT,STAGE,DEST,rows,table,offset,layers_at,rebuild,masks
from assess_local_registration import local_prediction
from audit_phase5_label_coverage import planetographic_to_planetocentric

BASE=ROOT/'data/phase5/annotation_first/centre_checks'

def run():
    for folder in ['windows','ledgers']:(BASE/folder).mkdir(exist_ok=True,parents=True)
    src=BASE.parent
    catalog=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    split={r['orbit']:r['split'] for r in rows(ROOT/'phase5_dataset_manifest.csv')}
    available={r['pair'] for r in rows(DEST/'counts.csv')}
    groups=defaultdict(list)
    for r in rows(src/'all_projected_matches.csv'):
        if float(r['basic_ellipse_fraction'])>=.95 and r['pair'] in available:groups[r['pair']].append(r)
    for p,targets in sorted(groups.items(),key=lambda item:(split[item[1][0]['orbit']]!='test',item[0])):
        ledger=BASE/'ledgers'/(p+'.csv')
        if ledger.exists():continue
        code=p.split('_')[2];base=STAGE/'framelets'/p;original=STAGE/'products'/p/'methane_label_geometry.tif'
        if not original.exists():base=OUT/'geometry_products'/p;original=base/'labelled_methane.tif'
        if not original.exists() and '27M00022' in p:base=OUT/'geometry_pilot';original=base/'labelled_methane.tif'
        status=STAGE/'alignment_status'/(p+'.json')
        if status.exists():control_files=list((STAGE/json.loads(status.read_text())['run']).glob('*controls.csv'))
        else:control_files=sorted((OUT/'local_registration_checks').glob('*/'+code+'_controls.csv'))[-1:]
        controls=[]
        for f in control_files:
            for r in rows(f):
                x,y,dx,dy=[float(r[k]) for k in ('x','y','dx','dy')]
                controls.append((x,y,dict(x=x+dx,y=y+dy,dx=dx,dy=dy)))
        outcomes=[]
        with ExitStack() as stack:
            op=lambda f:stack.enter_context(rasterio.open(f))
            ds=op(DEST/(p+'.tif') if (DEST/(p+'.tif')).exists() else original)
            rgb=op(ROOT/'data/phase4/products'/p/'observed_rgb_methane.tif')
            assert ds.shape==rgb.shape and ds.crs==rgb.crs and ds.transform==rgb.transform
            crs=CRS.from_user_input(ds.crs);proj=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
            period=(proj.transform(360,0)[0]-proj.transform(0,0)[0])/ds.transform.a;strips=[]
            for i,done in enumerate(sorted(base.glob('*/success')),1):
                d=op(done.parent/'map.cub');ox,oy=(~ds.transform)*(d.transform.c,d.transform.f)
                assert d.crs==ds.crs and np.allclose(d.res,ds.res) and np.allclose([ox,oy],np.rint([ox,oy]),atol=1e-5,rtol=0)
                strips.append((i,d,round(ox),round(oy),period))
            assert strips
            methane=ds.read(1);colors=rgb.read([2,3,4])
            for target in targets:
                idx=target['catalog_index'];cx,cy=int(target['x']),int(target['y']);x,y=cx-64,cy-64
                rec=dict(pair=p,index=idx,split=split[target['orbit']],x=x,y=y,dx=0,dy=0,status='incomplete_window',pixels=0,ellipse_fraction=0,file='')
                outcomes.append(rec)
                def inside(x,y):return x>=0 and y>=0 and x+128<=ds.width and y+128<=ds.height
                if not inside(x,y):continue
                channels=colors[:,y:y+128,x:x+128].astype(np.float32)
                if channels.min()<0 or channels.max()>=30000:continue
                if any((v:=offset(b,channels[1])) is None or v>2 for b in channels):
                    rec['status']='rgb_unverified';continue
                neighbors=[v for X,Y,v in controls if abs(X-cx)>160 or abs(Y-cy)>160]
                pred=local_prediction(np.array([cx,cy]),neighbors)
                shifts=[(0,0)]
                if pred is not None:shifts.append(tuple(np.rint(pred).astype(int)))
                rec['status']='methane_unverified'
                for dx,dy in dict.fromkeys(shifts):
                    mx,my=x-dx,y-dy
                    if not inside(mx,my):continue
                    a=methane[my:my+128,mx:mx+128].astype(np.float32)
                    if a.min()<0 or a.max()>=4000:continue
                    v=offset(a,channels[1])
                    if v is None or v>2:continue
                    source,ids=rebuild(layers_at(strips,mx,my))
                    assert np.array_equal(source,a)
                    obs=np.concatenate([a[None],channels]);strict,_=masks(obs,ids)
                    rec.update(pixels=int(strict.sum()),dx=int(dx),dy=int(dy),status='insufficient_interior')
                    if strict.sum()<1024:break
                    e=catalog[int(idx)];lat=float(e['lat']);h=float(e['angular_height'])/2
                    rx=period*float(e['angular_width'])/720
                    ys=proj.transform([0,0],planetographic_to_planetocentric(np.array([lat,min(90,lat+h)])))[1]
                    ry=abs(ys[1]-ys[0])/ds.res[1]
                    yy,xx=np.mgrid[-64:64,-64:64];ellipse=(xx/rx)**2+(yy/ry)**2<=1
                    Y,X=np.ogrid[-int(np.ceil(ry)):int(np.ceil(ry))+1,-int(np.ceil(rx)):int(np.ceil(rx))+1]
                    den=int(((X/rx)**2+(Y/ry)**2<=1).sum())
                    filename=p+'_'+idx+'.npz'
                    np.savez_compressed(BASE/'windows'/filename,observed=obs,valid_mask=strict,vortex_mask=strict&ellipse)
                    rec.update(status='checked',file=filename,ellipse_fraction=float((strict&ellipse).sum()/den));break
        tmp=ledger.with_suffix('.partial');table(tmp,outcomes);tmp.replace(ledger)
        print(code,len(outcomes),sum(r['status']=='checked' for r in outcomes),flush=True)
    outcomes=[r for f in sorted((BASE/'ledgers').glob('*.csv')) for r in rows(f)]
    table(BASE/'all_windows.csv',outcomes)
    print('checked',Counter(r['split'] for r in outcomes if r['status']=='checked'),'full',Counter(r['split'] for r in outcomes if float(r['ellipse_fraction'])>=.95))
if __name__=='__main__':run()

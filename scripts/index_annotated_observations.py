"""Find every available paired map for each same-flyby catalogue centre and check footprint coverage."""
from collections import Counter,defaultdict
from contextlib import ExitStack
import json
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from audit_phase5_label_coverage import planetographic_to_planetocentric
from restore_periodic_methane import ROOT,DEST,OUT,STAGE,rows,table

def run():
    dest=ROOT/'data/phase5/annotation_first';dest.mkdir(exist_ok=True)
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    by=defaultdict(list)
    for i,e in enumerate(cat):by[int(e['perijove'])].append(i)
    phase6=ROOT/'data/phase6_checked_experiment';xp=ROOT/'data/image_review/restored_window_review'
    windows=defaultdict(list)
    def add(p,x,y,file,key):
        with np.load(file) as z:windows[p].append((int(x),int(y),z[key].astype(bool)))
    for r in rows(phase6/'manifest.csv'):add(r['pair'],r['native_x'],r['native_y'],phase6/r['patch_path'],'valid_mask')
    prior=ROOT/'data/framelet_repeatability'
    for file in prior.glob('*_fresh_tiles.json'):
        for r in json.loads(file.read_text()):add(r['pair'],r['x'],r['y'],prior/'fresh_tiles'/r['file'],'strict')
    for filename in ['window_audit.csv','uncatalogued_screen.csv']:
        for r in rows(xp/filename):
            if r['status']=='candidate_window':
                key=r.get('index',f"grid_{r['x']}_{r['y']}")
                add(r['pair'],r['x'],r['y'],xp/'windows'/(r['pair']+'_'+key+'.npz'),'valid_mask')
    restored={r['index'] for r in rows(DEST/'changed_catalogue_footprints.csv') if float(r['before'])<.95<=float(r['after'])}
    meth=defaultdict(set);rgb=defaultdict(set);covered=defaultdict(list);allhits=[];products=set();partial=[]
    released=[r for r in rows(ROOT/'phase4b_final_manifest.csv') if r['usable_for_phase5']=='true']
    for obs in released:
        p=obs['pair'];products.add(p);ids=by[int(obs['orbit'])]
        if not ids:continue
        with ExitStack() as stack:
            op=lambda path:stack.enter_context(rasterio.open(path))
            ds=op(obs['product'])
            candidates=[DEST/(p+'.tif'),STAGE/'products'/p/'methane_label_geometry.tif',OUT/'geometry_products'/p/'labelled_methane.tif']
            if '27M00022' in p:candidates.append(OUT/'geometry_pilot/labelled_methane.tif')
            file=next((f for f in candidates if f.exists()),None)
            ch=op(file) if file else ds
            assert ds.shape==ch.shape and ds.crs==ch.crs and ds.transform==ch.transform
            a=ch.read(1);m=(a>=0)&(a<4000);b=np.ones(ds.shape,bool)
            for band in (2,3,4):
                v=ds.read(band);b&=(v>=0)&(v<30000)
            crs=CRS.from_user_input(ds.crs);tr=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
            lon=np.array([(-float(cat[i]['lon'])+180)%360-180 for i in ids]);lat=np.array([float(cat[i]['lat']) for i in ids])
            la=planetographic_to_planetocentric(lat);w=np.array([float(cat[i]['angular_width'])/2 for i in ids]);h=np.array([float(cat[i]['angular_height'])/2 for i in ids])
            strict_map=np.zeros(ds.shape,bool)
            for wx,wy,mask in windows[p]:
                strict_map[wy:wy+128,wx:wx+128]|=mask
            checks={}
            for turn in (0,-360,360):
                cx,cy=(~ds.transform)*tr.transform(lon+turn,la)
                ex,ey=(~ds.transform)*tr.transform(lon+turn+w,planetographic_to_planetocentric(np.clip(lat+h,-90,90)))
                rx,ry=abs(ex-cx),abs(ey-cy)
                near=(cx+rx>=0)&(cx-rx<ds.width)&(cy+ry>=0)&(cy-ry<ds.height)
                for j in np.flatnonzero(near):
                    i=ids[j];x,y=int(np.floor(cx[j])),int(np.floor(cy[j]))
                    inside=0<=x<ds.width and 0<=y<ds.height
                    if inside and m[y,x]:meth[obs['methane_rdr_pid']].add(i)
                    if inside and b[y,x]:rgb[obs['rgb_rdr_pid']].add(i)
                    if min(rx[j],ry[j])<=0:continue
                    X,Y=int(np.ceil(rx[j])),int(np.ceil(ry[j]))
                    l,t=max(0,x-X),max(0,y-Y);r,s=min(ds.width,x+X+1),min(ds.height,y+Y+1)
                    if l>=r or t>=s:continue
                    if i not in checks:
                        yy,xx=np.ogrid[-Y:Y+1,-X:X+1];ell=(xx/rx[j])**2+(yy/ry[j])**2<=1
                        checks[i]=[ell,np.zeros_like(ell),np.zeros_like(ell),False,x,y]
                    ell,joint,strict,*_=checks[i]
                    X,Y=ell.shape[1]//2,ell.shape[0]//2
                    l,t=max(0,x-X),max(0,y-Y);r,s=min(ds.width,x+X+1),min(ds.height,y+Y+1)
                    if l>=r or t>=s:continue
                    sl=np.s_[t-y+Y:s-y+Y,l-x+X:r-x+X]
                    joint[sl]|=m[t:s,l:r]&b[t:s,l:r]
                    strict[sl]|=strict_map[t:s,l:r]
                    if inside and m[y,x] and b[y,x] and not checks[i][3]:
                        checks[i][3:]=[True,x,y]
            for i,(ell,joint,strict,centre,x,y) in checks.items():
                valid=float(joint[ell].mean())
                if valid==0:continue
                row=dict(catalog_index=i,orbit=obs['orbit'],methane=obs['methane_rdr_pid'],rgb=obs['rgb_rdr_pid'],pair=p,x=x,y=y,basic_ellipse_fraction=valid,checked_window_ellipse_fraction=float(strict[ell].mean()))
                if centre:
                    allhits.append(row);covered[i].append(row)
                else:partial.append(row)
    if partial:table(dest/'edge_only_matches.csv',sorted(partial,key=lambda r:(r['catalog_index'],r['pair'])))
    allhits.sort(key=lambda r:(r['catalog_index'],r['pair']))
    table(dest/'all_projected_matches.csv',allhits)
    other=[];options=rows(ROOT/'phase4_alternate_rgb_candidates.csv')
    for r in options:
        mp,cp=r['methane_rdr_pid'],r['rgb_rdr_pid']
        if mp+'__'+cp in products:continue
        for i in sorted(meth.get(mp,set())&rgb.get(cp,set())):
            other.append(dict(catalog_index=i,methane=mp,rgb=cp,orbit=r['orbit'],gap_seconds=r['gap_s'],status='centre in separate local maps; joint projection and registration pending'))
    if other:table(dest/'alternate_observation_candidates.csv',other)
    alt=Counter(r['catalog_index'] for r in other);edges=Counter(r['catalog_index'] for r in partial);index=[]
    for i,e in enumerate(cat):
        rr=covered[i]
        index.append(dict(catalog_index=i,orbit=e['perijove'],projected_pairs=len(rr),edge_only_pairs=edges[i],basic_95_pairs=sum(r['basic_ellipse_fraction']>=.95 for r in rr),checked_95_pairs=sum(r['checked_window_ellipse_fraction']>=.95 for r in rr),alternate_candidates=alt[i],previously_restored_candidate=str(i) in restored))
    table(dest/'catalogue_index.csv',index)
    print('catalogue',len(cat),'projected centre matches',len(allhits),'IDs',sum(bool(i['projected_pairs']) for i in index),'pairs',len({r['pair'] for r in allhits}),'basic95 IDs',sum(bool(i['basic_95_pairs']) for i in index),'strict95 IDs',[(i['catalog_index'],i['orbit']) for i in index if i['checked_95_pairs']])
    print('restored strict95',sum(i['previously_restored_candidate'] and i['checked_95_pairs']>0 for i in index),'of',len(restored),'alternate rows',len(other),'pairs',len({(r['methane'],r['rgb']) for r in other}),'IDs',len(alt))
if __name__=='__main__':run()

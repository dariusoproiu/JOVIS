"""Compare RGB-only and paired pixel rankings in annotated vortices and their local surroundings."""
import json
from collections import Counter,defaultdict
import numpy as np
import rasterio
from rasterio.features import rasterize
from affine import Affine
from scipy.ndimage import uniform_filter,distance_transform_edt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from measure_oriented_catalogue_windows import ROOT,BASE,rows,table,outline

def run():
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    annotation=defaultdict(list)
    for i,e in enumerate(cat):annotation[int(e['perijove'])].append((i,e))
    candidates=defaultdict(list)
    for r in rows(BASE/'oriented_windows.csv'):
        if float(r['oriented_fraction'])>=.95:candidates[r['pair']].append(r)
    examples={}
    for p,rr in candidates.items():
        orbit=int(p.split('_')[2].split('M')[0])
        with rasterio.open(ROOT/'data/phase4/products'/rr[0]['methane_grid_parent']/'observed_rgb_methane.tif') as ds:
            from pyproj import CRS,Transformer
            c=CRS.from_user_input(ds.crs);pr=Transformer.from_crs(c.geodetic_crs,c,always_xy=True,force_over=True)
            period=(pr.transform(360,0)[0]-pr.transform(0,0)[0])/ds.res[0]
            # Reject non-target catalogue shapes that touch the comparison ring, including across the longitude seam.
            from measure_oriented_catalogue_windows import planetographic_to_planetocentric
            neighbors=[]
            for i,e in annotation[orbit]:
                east=(-float(e['lon'])+180)%360-180
                gx,gy=(~ds.transform)*pr.transform(east,float(planetographic_to_planetocentric(np.array(float(e['lat'])))))
                neighbors.append((i,e,gx,gy))
            for r in rr:
                x,y=int(r['x']),int(r['y']);idx=int(r['index'])
                roi,den,_=outline(cat[idx],ds,x,y)
                with np.load(BASE/'windows'/r['file']) as z:a=z['observed'];m=z['valid_mask'].astype(bool)
                positive=roi&m
                radius=max(3,float(np.sqrt(den/np.pi)))
                d=distance_transform_edt(~roi);ring=m&(d>=.25*radius)&(d<=1.5*radius)
                for i,e,gx,gy in neighbors:
                    if i==idx:continue
                    # A generous latitude/longitude prefilter scaled by native map and catalogue radius.
                    scale=max(float(e['rx']),float(e['ry']))*7000000/384/min(ds.res)
                    X=gx+round((x+64-gx)/period)*period
                    pad=scale*3/max(.05,np.cos(np.deg2rad(float(e['lat']))))+8
                    if X<x-pad or X>x+128+pad or gy<y-pad or gy>y+128+pad:continue
                    overlap,_,_=outline(e,ds,x,y)
                    ring &= ~overlap
                if min(positive.sum(),ring.sum())<24:continue
                # Precedence is based on sample support; never on classifier performance.
                priority=(float(r['oriented_fraction']),int(ring.sum()),p)
                if idx in examples and examples[idx][0]>=priority:continue
                seed=np.random.default_rng(idx)
                count=min(128,int(positive.sum()),int(ring.sum()))
                points=np.r_[seed.choice(np.flatnonzero(positive),count,False),seed.choice(np.flatnonzero(ring),count,False)]
                labels=np.r_[np.ones(count),np.zeros(count)]
                features=[]
                for band in [a[1],a[2],a[3],a[0]]:
                    # Use identical support in both arms and no location, ellipse or mask geometry features.
                    weight=uniform_filter(m.astype(float),9)
                    mean=uniform_filter(np.where(m,band,0).astype(float),9)/np.maximum(weight,1.e-8)
                    spread=np.sqrt(np.maximum(0,uniform_filter(np.where(m,band**2,0).astype(float),9)/np.maximum(weight,1.e-8)-mean**2))
                    features.extend(t.ravel()[points] for t in (band,band-mean,spread))
                examples[idx]=(priority,np.column_stack(features),labels,r,orbit)
    training=[e for e in examples.values() if e[3]['split']=='train']
    trainx=np.concatenate([e[1] for e in training]);trainy=np.concatenate([e[2] for e in training])
    weights=np.concatenate([np.full(len(e[2]),128/len(e[2])) for e in training])
    models=[]
    for size in (9,12):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=0))
        model.fit(trainx[:,:size],trainy,logisticregression__sample_weight=weights);models.append(model)
    scores=[]
    for idx,(_,x,y,r,orbit) in sorted(examples.items()):
        auc=[roc_auc_score(y,m.predict_proba(x[:,:k])[:,1]) for m,k in zip(models,(9,12))]
        scores.append(dict(index=idx,pair=r['pair'],orbit=orbit,split=r['split'],public_filter=r['public_filter'],pixels_per_class=len(y)//2,rgb_auc=auc[0],paired_auc=auc[1]))
    table(BASE/'vortex_contrast_per_annotation.csv',scores)
    for s in ('train','validation','test'):
        rr=[r for r in scores if r['split']==s]
        if rr:print(s,len(rr),len({r['orbit'] for r in rr}),round(np.mean([r['rgb_auc'] for r in rr]),4),round(np.mean([r['paired_auc'] for r in rr]),4))
if __name__=='__main__':run()

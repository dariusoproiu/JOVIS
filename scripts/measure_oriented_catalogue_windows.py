"""Rasterize the catalogue authors' rotated shapes in native RGB map coordinates."""
import json,sys
from collections import Counter
import numpy as np
import rasterio
from affine import Affine
from rasterio.features import rasterize
from pyproj import CRS,Transformer
from PIL import Image,ImageDraw
from check_catalogue_centres import ROOT,BASE,rows,table,planetographic_to_planetocentric

ref=ROOT/'data/phase5/reference/jovian-vortex-hunter-aggregation/CircleTheVortex'
sys.path.insert(0,str(ref/'aggregation'))
from shape_utils import params_to_shape

def outline(e,ds,x,y):
    # JVH utils.pixel_to_lonlat, centred at the published annotation centre as in BaseVortex.from_dict.
    lon0=float(e['lon']);lat0=float(e['lat']);angle=np.deg2rad(lat0)
    re=71492e3;rp=re*(1-.06487);scale=7000e3/384
    rln=re/np.sqrt(1+(rp/re*np.tan(angle))**2)
    rlt=rln/(np.cos(angle)*(np.sin(angle)**2+(re/rp*np.cos(angle))**2))
    poly=params_to_shape((0.,0.,float(e['rx']),float(e['ry']),float(e['angle'])))
    px,py=np.array(poly.exterior.coords).T
    east=(-lon0+180)%360-180+np.rad2deg(px*scale/rln)
    lat=planetographic_to_planetocentric(lat0-np.rad2deg(py*scale/rlt))
    crs=CRS.from_user_input(ds.crs);tr=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
    cols,rr=(~ds.transform)*tr.transform(east,lat)
    period=(tr.transform(360,0)[0]-tr.transform(0,0)[0])/ds.res[0]
    cols+=round((x+64-np.mean(cols[:-1]))/period)*period
    points=np.column_stack((cols,rr));l,t=np.floor(points.min(0)).astype(int);r,b=np.ceil(points.max(0)).astype(int)
    geom={'type':'Polygon','coordinates':[points.tolist()]}
    if r<=l or b<=t:return np.zeros((128,128),bool),0,points
    full=rasterize([(geom,1)],out_shape=(b-t,r-l),transform=Affine.translation(l,t))
    tile=rasterize([(geom,1)],out_shape=(128,128),transform=Affine.translation(x,y)).astype(bool)
    return tile,int(full.sum()),points

def run():
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    (BASE/'overlays').mkdir(exist_ok=True);out=[]
    from collections import defaultdict
    from shutil import copyfile
    groups=defaultdict(list)
    for ledger in sorted((BASE/'ledgers').glob('*.csv')):
        groups[ledger.stem].extend(rows(ledger))
    alternate=BASE.parent/'alternate_checks'
    for a in rows(alternate/'all_windows.csv'):
        if a['status']!='checked_alternate':continue
        groups[a['methane_parent']].append(dict(pair=a['pair'],index=a['catalog_index'],split=a['split'],x=a['x'],y=a['y'],dx=a['dx'],dy=a['dy'],status='checked',pixels=a['strict_pixels'],ellipse_fraction='',file=a['file']))
        copyfile(alternate/'windows'/a['file'],BASE/'windows'/a['file'])
    for parent,records in groups.items():
        with rasterio.open(ROOT/'data/phase4/products'/parent/'observed_rgb_methane.tif') as ds:
            for r in records:
                r['methane_grid_parent']=parent
                if r['status']!='checked':continue
                e=cat[int(r['index'])];x,y=int(r['x']),int(r['y'])
                roi,den,points=outline(e,ds,x,y)
                with np.load(BASE/'windows'/r['file']) as z:
                    a=z['observed'];m=z['valid_mask'].astype(bool)
                cov=float((roi&m).sum()/den) if den else 0
                public=len(e.get('extracts',[]))>4 and np.sqrt(max(0,1-float(e['sigma'])**2))>.7 and 'subject_ids' in e
                r.update(oriented_fraction=cov,public_filter=bool(public),ellipse_pixels=den)
                out.append(r)
                if cov<.95:continue
                im=Image.new('RGB',(384,148),'white');draw=ImageDraw.Draw(im)
                def stretch(v):
                    lo,hi=np.percentile(v,[1,99]);return np.uint8(np.clip((v-lo)/max(1,hi-lo),0,1)*255)
                rgb=np.stack([stretch(b) for b in a[1:]],axis=-1)
                ch=np.repeat(stretch(a[0])[:,:,None],3,axis=2)
                screen=ch.copy();screen[~m]=[51,63,75]
                for j,img in enumerate([rgb,ch,screen]):
                    im.paste(Image.fromarray(img),(j*128,20));draw.line([(float(X-x+j*128),float(Y-y+20)) for X,Y in points],fill='#ffaa30',width=1)
                draw.text((3,2),f"#{r['index']}   RGB                 methane             screened methane",fill='black')
                im.save(BASE/'overlays'/(r['file'][:-4]+'.png'))
    table(BASE/'oriented_windows.csv',out)
    sections=[]
    for split in ('train','validation','test'):
        cards=[]
        for row in out:
            if row['split']!=split or row['oriented_fraction']<.95:continue
            image='overlays/'+row['file'][:-4]+'.png'
            cards.append(f'<figure><a href="{image}"><img loading="lazy" src="{image}"></a><figcaption>{row["pair"].split("_")[2]} | catalogue {row["index"]} | {row["oriented_fraction"]:.1%} covered</figcaption></figure>')
        sections.append('<h2>'+split.title()+'</h2><main>'+''.join(cards)+'</main>')
    (BASE/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>JOVIS annotated vortices</title><style>body{font:16px system-ui;margin:2rem}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}figure{margin:0}img{width:100%}</style><h1>Annotated vortices with at least 95% checked coverage</h1><p>Orange traces the projected catalogue outline. The third panel shows the methane pixels retained by the quality screen. Grey marks excluded pixels. Repeated catalogue IDs are separate views of one annotation.</p>'+''.join(sections),encoding='utf8')
    for s in ('train','validation','test'):
        a=[r for r in out if r['split']==s];sel=[r for r in a if r['oriented_fraction']>=.95]
        print(s,len(a),len({r['pair'] for r in a}),len(sel),len({r['index'] for r in sel}),len({r['index'] for r in sel if r['public_filter']}))
if __name__=='__main__':run()

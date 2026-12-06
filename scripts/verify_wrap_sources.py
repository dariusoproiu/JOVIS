"""Trace a fixed random sample of restored pixels per product back through geographic coordinates."""
from contextlib import ExitStack
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from restore_periodic_methane import DEST,ROOT,OUT,STAGE,rows,table

def verify():
    rng=np.random.default_rng(25144);records=[]
    for row in rows(DEST/'counts.csv'):
        if int(row['restored_native_map_samples'])==0:continue
        p=row['pair'];base=STAGE/'framelets'/p;old=STAGE/'products'/p/'methane_label_geometry.tif'
        if not old.exists():base=OUT/'geometry_products'/p;old=base/'labelled_methane.tif'
        if not old.exists() and '27M00022' in p:base=OUT/'geometry_pilot';old=base/'labelled_methane.tif'
        with rasterio.open(old) as first,rasterio.open(DEST/(p+'.tif')) as new:
            olddata=first.read(1);data=new.read(1);newly=(olddata==first.nodata)&(data!=new.nodata)
            assert newly.sum()==int(row['restored_native_map_samples']) and np.array_equal(olddata[~newly],data[~newly])
            iy,ix=np.where(newly);sel=rng.choice(len(ix),size=min(200,len(ix)),replace=False);iy,ix=iy[sel],ix[sel]
            xx,yy=new.transform*(ix+.5,iy+.5)
            crs=CRS.from_user_input(new.crs);geog=crs.geodetic_crs
            lon,lat=Transformer.from_crs(crs,geog,always_xy=True,force_over=True).transform(xx,yy)
            proj=Transformer.from_crs(geog,crs,always_xy=True,force_over=True)
            locations=[proj.transform(lon+delta,lat) for delta in (360,-360)]
            expected=np.full(len(sel),-32768)
            for done in sorted(base.glob('*/success')):
                with rasterio.open(done.parent/'map.cub') as strip:
                    for x,y in locations:
                        cols,rr=(~strip.transform)*(x,y)
                        cols,rr=np.floor(cols).astype(int),np.floor(rr).astype(int)
                        use=np.where((cols>=0)&(cols<strip.width)&(rr>=0)&(rr<strip.height))[0]
                        if len(use):
                            vals=strip.read(1)[rr[use],cols[use]]
                            ok=(vals>=0)&(vals<32760);expected[use[ok]]=vals[ok]
            assert np.array_equal(expected,data[iy,ix]),p
            records.append(dict(pair=p,random_locations_verified=len(sel)))
    table(DEST/'verification.csv',records);print('Verified',sum(r['random_locations_verified'] for r in records),'locations across',len(records),'products.')
if __name__=='__main__':verify()

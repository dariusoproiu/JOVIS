"""Restore measured strip pixels at equivalent longitudes on equirectangular reference grids."""
from pathlib import Path
import numpy as np
import rasterio
from pyproj import CRS,Transformer
from revise_observed_corpus import ROOT,OUT,rows,table
from run_label_calibration_batch import STAGE
DEST=ROOT/'data/image_review/periodic_methane'

def recover(base,ds,buffer):
    crs=CRS.from_user_input(ds.crs)
    if crs.coordinate_operation.method_name.lower().find('equidistant cylindrical')<0 and 'Equirectangular' not in ds.crs.to_wkt():
        raise ValueError('Expected equirectangular map')
    proj=Transformer.from_crs(crs.geodetic_crs,crs,always_xy=True,force_over=True)
    period=(proj.transform(360,0)[0]-proj.transform(0,0)[0])/ds.transform.a
    assert period>0 and ds.transform.b==ds.transform.d==0
    missing=buffer==ds.nodata
    changes=[]
    for done in sorted(base.glob('*/success')):
        with rasterio.open(done.parent/'map.cub') as strip:
            ox,oy=(~ds.transform)*(strip.transform.c,strip.transform.f)
            assert ds.crs==strip.crs and np.allclose(strip.res,ds.res,atol=1e-5,rtol=0)
            assert abs(ox-round(ox))<1e-5 and abs(oy-round(oy))<1e-5
            y=round(oy)
            for turn in (-1,1):
                x=round(ox+turn*period)
                l,t=max(x,0),max(y,0);r,b=min(x+strip.width,ds.width),min(y+strip.height,ds.height)
                if r<=l or b<=t:continue
                vals=strip.read(1,window=((t-y,b-y),(l-x,r-x)))
                sl=np.s_[t:b,l:r];ok=missing[sl]&(vals>=0)&(vals<32760)
                if not ok.any():continue
                dest=buffer[sl];new=int((ok&(dest==ds.nodata)).sum())
                dest[ok]=vals[ok]
                # Verify the inverse longitude transform at both ends of the overlap.
                for col in [l,r-1]:
                    assert abs(((col+.5-ox)-turn*period)-(col-x+.5))<=.50001
                changes.append(dict(framelet=done.parent.name,turn=turn,contributions=int(ok.sum()),new_pixels=new,
                                    grid_rounding_pixels=abs(x-ox-turn*period)))
    return changes

def run():
    DEST.mkdir(exist_ok=True)
    counts=[];sources=[]
    for row in rows(ROOT/'data/image_review/planet_views.csv'):
        p=row['pair'];old=STAGE/'products'/p/'methane_label_geometry.tif';base=STAGE/'framelets'/p
        if not old.exists():base=OUT/'geometry_products'/p;old=base/'labelled_methane.tif'
        if not old.exists() and '27M00022' in p:base=OUT/'geometry_pilot';old=base/'labelled_methane.tif'
        if not old.exists():continue
        with rasterio.open(old) as ds:
            original=ds.read(1);updated=original.copy();valid=original!=ds.nodata
            changes=recover(base,ds,updated);added=(~valid)&(updated!=ds.nodata)
            assert np.array_equal(original[valid],updated[valid])
            assert added.sum()==sum(r['new_pixels'] for r in changes)
            if added.any():
                final=DEST/(p+'.tif');temp=final.with_suffix('.partial.tif')
                with rasterio.open(temp,'w',**ds.profile) as output:output.write(updated,1)
                with rasterio.open(temp) as check:
                    assert ds.crs==check.crs and ds.transform==check.transform and np.array_equal(check.read(1),updated)
                temp.replace(final)
            counts.append(dict(pair=p,original_map_samples=int(valid.sum()),restored_native_map_samples=int(added.sum())))
            sources.extend(dict(pair=p,**r) for r in changes)
    table(DEST/'counts.csv',counts);table(DEST/'source_ledger.csv',sources)
    print(len(counts),sum(r['restored_native_map_samples']>0 for r in counts),sum(r['restored_native_map_samples'] for r in counts))

if __name__=='__main__':run()

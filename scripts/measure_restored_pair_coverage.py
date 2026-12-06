"""Count restored geometry coverage against real RGB measurements and catalogue ellipses."""
import numpy as np
import rasterio
from restore_periodic_methane import ROOT,DEST,STAGE,OUT,rows,table

def run():
    matches=rows(ROOT/'phase5_vortex_product_matches.csv')
    records=[];counts=[]
    for row in rows(DEST/'counts.csv'):
        p=row['pair'];file=DEST/(p+'.tif')
        if not file.exists():continue
        old=STAGE/'products'/p/'methane_label_geometry.tif'
        if not old.exists():old=OUT/'geometry_products'/p/'labelled_methane.tif'
        if not old.exists():old=OUT/'geometry_pilot/labelled_methane.tif'
        with rasterio.open(file) as ds,rasterio.open(old) as prior,rasterio.open(ROOT/'data/phase4/products'/p/'observed_rgb_methane.tif') as src:
            a,b=prior.read(1),ds.read(1)
            eligible=np.ones(a.shape,bool)
            for i in (2,3,4):
                c=src.read(i);eligible&=(c>=0)&(c<30000)
            new=(a==prior.nodata)&(b!=ds.nodata)
            intersect=int((new&eligible&(b>=0)&(b<4000)).sum())
            counts.append(dict(pair=p,restored=int(new.sum()),restored_with_in_range_rgb_and_methane=intersect))
            before=eligible&(a>=0)&(a<4000);after=eligible&(b>=0)&(b<4000)
            for r in matches:
                if r['pair']!=p:continue
                x,y=int(r['column']),int(r['row']);rx,ry=float(r['ellipse_radius_columns']),float(r['ellipse_radius_rows'])
                if min(rx,ry)<=0:continue
                l,t=int(np.floor(x-rx)),int(np.floor(y-ry));rr,bb=int(np.ceil(x+rx))+1,int(np.ceil(y+ry))+1
                yy,xx=np.ogrid[t:bb,l:rr];ellipse=((xx-x)/rx)**2+((yy-y)/ry)**2<=1;den=ellipse.sum()
                L,T=max(0,l),max(0,t);R,B=min(rr,ds.width),min(bb,ds.height)
                if L>=R or T>=B or not den:continue
                mask=ellipse[T-t:B-t,L-l:R-l]
                pre=int((mask&before[T:B,L:R]).sum());post=int((mask&after[T:B,L:R]).sum())
                if post>pre:records.append(dict(pair=p,index=r['catalog_index'],ellipse_pixels=den,before=pre/den,after=post/den))
    table(DEST/'paired_counts.csv',counts)
    if records:table(DEST/'changed_catalogue_footprints.csv',records)
    newly={r['index'] for r in records if r['before']<.95<=r['after']}
    print('In-range paired samples restored:',sum(r['restored_with_in_range_rgb_and_methane'] for r in counts),'catalogue IDs crossing 95% in at least one pair',len(newly))
if __name__=='__main__':run()

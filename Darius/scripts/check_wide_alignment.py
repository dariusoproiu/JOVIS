"""Independent wide-field translation screen in valid interiors of the frozen crops."""
from collections import defaultdict
import numpy as np
from scipy import ndimage as nd
from scipy.signal import correlate
from revise_observed_corpus import OUT,rows,table

def features(x,mask):
    # Downsample normalized convolution to avoid a false edge at a mask boundary.
    weight=nd.gaussian_filter(mask.astype(float),2)
    s=nd.gaussian_filter(x*mask,2)/np.maximum(weight,.01)
    s=s[::4,::4]
    broad=nd.gaussian_filter(s,3)
    detail=s-broad
    return detail

def score_shift(x,y,valid):
    m=nd.binary_erosion(valid,iterations=12)[::4,::4].astype(float)
    def corr(a,b):return correlate(a,b,mode="full",method="fft")[35:92,35:92]
    xx=features(x,valid); yy=features(y,valid)
    for q in (xx,yy):
        lo,hi=np.percentile(q[m>0],[2,98]);np.clip(q,lo,hi,out=q)
    n=corr(m,m); nx=np.maximum(n,1)
    sx=corr(xx*m,m); sy=corr(m,yy*m)
    numerator=corr(xx*m,yy*m)-sx*sy/nx
    den=np.sqrt(np.maximum(1e-10,(corr(xx*xx*m,m)-sx*sx/nx)*(corr(m,yy*yy*m)-sy*sy/nx)))
    score=np.where(n>.43*m.sum(),np.abs(numerator)/den,0)
    iy,ix=np.unravel_index(np.argmax(score),score.shape)
    return (int(iy-28)*4,int(ix-28)*4,float(score[iy,ix]),float(score[28,28]))

def main():
    records=rows(OUT/"phase5_dataset_manifest.csv")
    result=[]
    for row in records:
        with np.load(row["patch_path"]) as z:a=z["observed"];valid=z["valid_mask"]>0
        dy,dx,peak,zero=score_shift(a[0],a[1:].mean(axis=0),valid)
        result.append(dict(pair=row["pair"],catalog_index=row["catalog_index"],row=row["row"],column=row["column"],source_m_per_px=row["source_pixel_size_x_m"],dy_patch=dy,dx_patch=dx,peak=peak,zero=zero))
    table(OUT/"wide_alignment.csv",result)
    for key in ("30M00018","27M00022"):
        rr=sorted((r for r in result if key in r["pair"]),key=lambda r:-r["peak"])
        print(key,[(r["catalog_index"],r["dy_patch"],r["dx_patch"],round(r["peak"],2),round(r["zero"],2)) for r in rr[:12]])
if __name__=="__main__":main()

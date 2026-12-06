"""Fit reproducible RGB-only linear, quadratic and multiscale baselines."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from phase7_geometry import rows, json_write


def features(observed, known, normalize):
    image=(observed[1:]-normalize[0][:,None,None])/normalize[1][:,None,None]
    visible=((observed[1:]>0)&(observed[1:]<30000)&np.isfinite(observed[1:])).all(axis=0)
    image=np.where(visible,image,0)
    red,green,blue=image[:,known].astype(np.float64)
    basic=np.stack((np.ones(red.size),red,green,blue,red**2,green**2,blue**2,red*green,red*blue,green*blue),axis=1)
    more=[basic]
    for width in (2.,8.,18.):
        support=ndi.gaussian_filter(visible.astype(np.float32),width)
        mean=ndi.gaussian_filter(image,sigma=(0,width,width))/np.maximum(support,.05)
        selected=mean[:,known].astype(np.float64).T
        more.extend((selected,np.square(selected)))
    matrix=np.concatenate(more,axis=1)
    return dict(linear=matrix[:,:4],quadratic=matrix[:,:10],multiscale=matrix)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    normal=json.loads((args.data/"normalization.json").read_bytes())
    normalize=np.array(normal["mean"][1:]),np.array(normal["std"][1:])
    manifest=rows(args.data/"manifest.csv")
    accumulator={}
    for row in (r for r in manifest if r["split"]=="train"):
        with np.load(args.data/row["patch_path"]) as sample:
            z=sample["observed"]
            mask=sample["valid_mask"].astype(bool)
        target=z[0,mask].astype(np.float64)
        for label,x in features(z,mask,normalize).items():
            if label not in accumulator:
                accumulator[label]=[x.T@x,x.T@target,len(x)]
            else:
                accumulator[label][0]+=x.T@x
                accumulator[label][1]+=x.T@target
                accumulator[label][2]+=len(x)
    coefficients={}
    for label,(xx,xy,count) in accumulator.items():
        regularizer=.001*count*np.eye(len(xy))
        regularizer[0,0]=0
        coefficients[label]=np.linalg.solve(xx+regularizer,xy)
    audit={}
    for split in ("validation","test"):
        stats=defaultdict(lambda:np.zeros(3))
        for row in (r for r in manifest if r["split"]==split):
            with np.load(args.data/row["patch_path"]) as chip:
                bands=chip["observed"]
                valid=chip["valid_mask"].astype(bool)
            target=bands[0,valid]
            xs=features(bands,valid,normalize)
            for label,x in xs.items():
                values=np.clip(x@coefficients[label],0,3999.999)-target
                scores=np.array([len(values),abs(values).sum(),np.square(values).sum()])
                stats[(label,"all")]+=scores
                if row["evaluation_set"]=="previous_74":
                    stats[(label,"frozen")]+=scores
        grouped=defaultdict(dict)
        for (label,score),(n,s1,s2) in stats.items():
            grouped[label][score]=dict(pixels=int(n),mae=float(s1/n),rmse=float(np.sqrt(s2/n)))
        audit[split]=dict(grouped)
    selected=min(audit["validation"],key=lambda x:audit["validation"][x]["all"]["mae"])
    json_write(args.data/"rgb_only_regression_baselines.json",dict(selected=selected,stats=audit,
        coefficients={label:p.tolist() for label,p in coefficients.items()},train_normalization=normal,
        feature_description="RGB with quadratic products and optional smoothed RGB statistics at 2, 8 and 18 pixels. No observed methane input."))
    print(selected,{key:round(value["all"]["mae"],3) for key,value in audit["test"].items()},flush=True)


if __name__=="__main__":
    main()

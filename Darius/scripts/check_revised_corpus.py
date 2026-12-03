"""Verify the frozen tensors and measure local cross-band displacement in textured interiors."""
import csv
import json
from collections import defaultdict,Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

from revise_observed_corpus import OUT, ROOT, checksum, rows, table


def local_shift(a, valid):
    # High-pass images reduce the influence of illumination and outer boundaries.
    lum=np.mean(a[1:],axis=0)
    core=ndimage.binary_erosion(valid,iterations=14)
    y,x=np.where(core[8:-8:4,8:-8:4])
    if len(y)<400: return None
    y,x=8+4*y,8+4*x
    def detail(v):
        smooth=ndimage.gaussian_filter(v,1)
        return smooth-ndimage.gaussian_filter(smooth,4)
    m=detail(a[0])[y,x]; m-=m.mean()
    d=detail(lum); scores={}
    for dy in range(-4,5):
        for dx in range(-4,5):
            s=d[y+dy,x+dx];s-=s.mean()
            scores[(dy,dx)]=abs(float(m@s))/max(1e-9,float(np.linalg.norm(s)*np.linalg.norm(m)))
    peak=max(scores,key=scores.get)
    return (*peak,scores[peak],scores[peak]-scores[(0,0)])


def main():
    records=rows(OUT/"phase5_dataset_manifest.csv")
    norm=json.loads((OUT/"phase5_train_normalization.json").read_text())
    ids=set();orbits=defaultdict(set); hist=np.zeros(65537,dtype=np.int64); lhs=np.zeros((4,4));rhs=np.zeros(4)
    diagnostics=[]; totals=np.zeros(4);squares=np.zeros(4);n=0
    pairs=defaultdict(list)
    for row in records:
        assert row["catalog_index"] not in ids
        ids.add(row["catalog_index"]);orbits[row["split"]].add(row["orbit"])
        pairs[row["pair"]].append(row)
        with np.load(row["patch_path"]) as z:
            a=z["observed"];v=z["valid_mask"].astype(bool);roi=z["vortex_mask"].astype(bool)
        assert a.shape==(4,256,256) and np.isfinite(a).all() and np.all(a[:,~v]==0)
        assert np.all(a[:,v]>=0) and (a[0,v]<4000).all() and v.mean()>=.80 and not (roi&~v).any() and roi.any()
        if row["split"]=="train":
            t=a[:,v].astype(float);totals+=t.sum(1);squares+=(t*t).sum(1);n+=v.sum()
            hist+=np.bincount(t[0].round().astype(int),minlength=len(hist))
            features=np.vstack([np.ones(t.shape[1]),t[1:]])
            lhs+=features@features.T;rhs+=features@t[0]
    assert not(orbits["train"]&orbits["test"] or orbits["validation"]&orbits["test"] or orbits["train"]&orbits["validation"])
    assert np.allclose(totals/n,norm["mean"]) and np.allclose(np.sqrt(squares/n-(totals/n)**2),norm["std"])
    for pair,rr in pairs.items():
        for ix in np.unique(np.linspace(0,len(rr)-1,min(9,len(rr))).astype(int)):
            row=rr[ix]
            with np.load(row["patch_path"]) as z: val=local_shift(z["observed"],z["valid_mask"].astype(bool))
            if val:
                dy,dx,score,gain=val
                diagnostics.append(dict(pair=pair,catalog_index=row["catalog_index"],dy=dy,dx=dx,abs_correlation=score,gain=gain))
    table(OUT/"local_alignment.csv",diagnostics)
    from collections import Counter
    suspect=[]
    for pair in pairs:
        evidence=[r for r in diagnostics if r["pair"]==pair]
        peaks=Counter((r["dy"],r["dx"]) for r in evidence if r["abs_correlation"]>=.35 and r["gain"]>=.12 and max(abs(r["dx"]),abs(r["dy"]))>=2)
        if peaks and peaks.most_common(1)[0][1]>=max(3,.5*len(evidence)):suspect.append(pair)
    result=dict(examples=len(ids),counts=Counter(r["split"] for r in records),orbits={s:sorted(map(int,x)) for s,x in orbits.items()},parents=len(pairs),alignment_samples=len(diagnostics),repeatable_shift_flags=suspect,median_rounded=int(np.searchsorted(hist.cumsum(),hist.sum()/2)),linear_rgb_coefficients=np.linalg.solve(lhs,rhs).tolist(),manifest_sha256=checksum(OUT/"phase5_dataset_manifest.csv"))
    (OUT/"verification.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if suspect: raise RuntimeError("inspect repeatable local displacements before training")
if __name__=="__main__":main()

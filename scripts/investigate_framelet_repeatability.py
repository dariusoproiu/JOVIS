"""Check source repeatability with mask identity withheld from the comparison."""
from pathlib import Path
from collections import Counter, defaultdict
import json, sys
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates, uniform_filter, minimum_filter
from PIL import Image, ImageDraw
from prepare_single_strip_windows import main as visit
from revise_observed_corpus import ROOT, rows, table
from run_label_calibration_batch import STAGE

dest=ROOT/"data/framelet_repeatability"
dest.mkdir(exist_ok=True)
policy=dict(patch_width=11, minimum_correlation=.60, shifted_margin=.15,
            minimum_local_std=1., negative_control_horizontal_shift=9,
            prospective_orbit=14, prospective_pair="14M00015")
policy_path=dest/"frozen_rule.json"
if policy_path.exists():
    assert json.loads(policy_path.read_text())==policy
else:
    policy_path.write_text(json.dumps(policy,indent=2))
counts=[]
examples=[]
rng=np.random.default_rng(714)

def score(a,b,width=11):
    valid=np.isfinite(a)&np.isfinite(b)
    ok=minimum_filter(valid.astype("uint8"),width,mode="constant")>0
    a,b=[np.where(valid,t,0).astype(float) for t in (a,b)]
    def mean(t):return uniform_filter(t,width)
    ma,mb=mean(a),mean(b)
    va=np.maximum(0,mean(a*a)-ma*ma)
    vb=np.maximum(0,mean(b*b)-mb*mb)
    ok &= (va>=1)&(vb>=1)
    return np.where(ok,(mean(a*b)-ma*mb)/np.sqrt(np.maximum(va*vb,1.e-12)),np.nan)

def evidence(a,b):
    direct=score(a,b)
    controls=[]
    for shift in (-9,9):
        shifted=np.roll(b,shift,axis=1)
        if shift>0:shifted[:,:shift]=np.nan
        else:shifted[:,shift:]=np.nan
        controls.append(score(a,shifted))
    null=np.maximum(*controls)
    tested=np.isfinite(direct)&np.isfinite(null)
    return tested,tested&(direct>=.6)&(direct>=null+.15)

def narrow(a,b):
    direct=score(a,b,5)
    null=np.full_like(direct,np.nan)
    for axis in (0,1):
        for shift in (-3,3):
            v=np.roll(b,shift,axis=axis)
            cut=[slice(None)]*2;cut[axis]=slice(0,shift) if shift>0 else slice(shift,None)
            v[tuple(cut)]=np.nan
            null=np.fmax(null,score(a,v,5))
    tested=np.isfinite(direct)&np.isfinite(null)
    return tested,tested&(direct>=.6)&(direct>=null+.15)

def blind_visit(row,layers,coord,obs):
    name=Path(row['patch_path']).name
    with np.load(ROOT/'data/image_review/mask_ablation/windows'/name) as z:
        strict=z['dominant_four_screens']
        extra=z['channel_agreement_diagnostic']&~strict
    selected=np.full(strict.shape,np.nan)
    available=np.zeros_like(strict);tested=available.copy();repeat=available.copy()
    # Last valid source wins in the original mosaic. Require an exact match to its warped value.
    warped=[]
    for frame,layer in layers:
        w=map_coordinates(layer,coord,order=1,prefilter=False,mode='constant',cval=np.nan)
        warped.append((frame,w))
        selected[np.isfinite(w)]=frame
    nt=available.copy();nr=available.copy()
    opts=[]
    for i,(frame,a) in enumerate(warped):
        owned=(selected==frame)&(abs(a-obs[0])<=.02)
        for alt,b in warped[:i]:
            overlap=owned&np.isfinite(b)
            if not overlap.any():continue
            t,r=evidence(a,b)
            # Use the most recent independent source with full patch/shift support.
            available|=overlap
            tested|=overlap&t
            repeat[overlap&t]=r[overlap&t]
            narrow_t,narrow_r=narrow(a,b)
            nt|=overlap&narrow_t;nr[overlap&narrow_t]=narrow_r[overlap&narrow_t]
            opts.append((overlap,a,b))
    for group,mask in [('released',strict),('disagreement',extra)]:
        counts.append(dict(window=name,orbit=row['orbit'],group=group,pixels=int(mask.sum()),
                           alternate=int((mask&available).sum()),tested=int((mask&tested).sum()),repeat=int((mask&repeat).sum()),narrow_tested=int((mask&nt).sum()),narrow_repeat=int((mask&nr).sum())))
        for eligible,a,b in opts[::-1]:
            e=eligible&mask
            e[:12]=e[-12:]=False;e[:,:12]=e[:,-12:]=False
            yy,xx=np.where(e)
            if len(xx):
                j=rng.integers(len(xx));y,x=yy[j],xx[j]
                sl=np.s_[y-12:y+13,x-12:x+13]
                examples.append((row['orbit'],group,name,x,y,a[sl].copy(),b[sl].copy()))
                break

def training():
    visit(source_review=blind_visit)
    table(dest/'training_counts.csv',counts)
    rng.shuffle(examples)
    chosen=[]; seen=set()
    for e in examples:
        key=e[:2]
        if key not in seen:chosen.append(e);seen.add(key)
    rng.shuffle(chosen)
    if chosen:
        im=Image.new('RGB',(560,90*((len(chosen)+3)//4)),'white')
        d=ImageDraw.Draw(im); key=[]
        for j,(orbit,group,name,x,y,a,b) in enumerate(chosen):
            col=(j%4)*140;row=(j//4)*90
            for n,patch in enumerate((a,b)):
                lo,hi=np.nanpercentile(patch,[2,98])
                grey=np.nan_to_num(np.clip((patch-lo)/max(1,hi-lo),0,1))
                rgb=np.repeat(np.uint8(255*grey)[:,:,None],3,axis=2);rgb[~np.isfinite(patch)]=[70,99,120]
                im.paste(Image.fromarray(rgb).resize((65,65)),(col+n*66,row))
            d.text((col,row+65),str(j+1),fill='black')
            key.append(dict(id=j+1,group=group,orbit=orbit,window=name,x=x,y=y))
        im.save(dest/'blind_pairs.png');table(dest/'blind_key.csv',key)
    for g in ['released','disagreement']:
        print(g,{k:sum(r[k] for r in counts if r['group']==g) for k in ['pixels','alternate','tested','repeat','narrow_tested','narrow_repeat']})

def prospective():
    # Examine consecutive independent exposures on their common projected grid, with no RGB selection.
    folder=next((STAGE/'framelets').glob('*14M00015*'))
    total=Counter()
    files=sorted(folder.glob('*/success'))
    records=[]
    for f,h in zip(files,files[1:]):
        with rasterio.open(f.parent/'map.cub') as a,rasterio.open(h.parent/'map.cub') as b:
            x,y=(~a.transform)*(b.transform.c,b.transform.f)
            assert a.crs==b.crs and np.allclose(a.res,b.res) and np.allclose([x,y],np.rint([x,y]),rtol=0,atol=1e-5)
            x,y=round(x),round(y);l,t=max(x,0),max(y,0);r,s=min(a.width,x+b.width),min(a.height,y+b.height)
            if r<=l or s<=t:continue
            aa=a.read(1,window=((t,s),(l,r))).astype(float)
            bb=b.read(1,window=((t-y,s-y),(l-x,r-x))).astype(float)
            for v in [aa,bb]:v[(v<0)|(v>=4000)]=np.nan
            valid=np.isfinite(aa)&np.isfinite(bb)
            tested,repeat=evidence(aa,bb)
            nt,nr=narrow(aa,bb)
            item=dict(overlap=int(valid.sum()),tested=int(tested.sum()),repeat=int(repeat.sum()),narrow_tested=int(nt.sum()),narrow_repeat=int(nr.sum()))
            total.update(item)
            records.append(dict(first=f.parent.name,second=h.parent.name,**item))
    table(dest/'PJ14_source_counts.csv',records);print('PJ14',total)

if __name__=='__main__':
    (prospective if sys.argv[1:] == ['prospective'] else training)()

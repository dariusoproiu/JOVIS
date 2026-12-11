"""Refine Stage 3B proposals using a pure Gaussian ellipse loss."""
import argparse
import hashlib
import json

import numpy as np
import torch

import refine_experiment2_stage3_ellipses as oldref
import run_experiment2_stage3b as b


def gaussian_loss(p,t):
    """Hellinger distance of the two ellipse-induced Gaussian distributions."""
    x,a,b,c=oldref.covariance(p.float())
    y,d,e,f=oldref.covariance(t.float())
    v=x-y
    aa,bb,cc=(a+d)/2,(b+e)/2,(c+f)/2
    det=(aa*bb-cc.square()).clamp_min(1e-8)
    shift=(bb*v[:,0].square()+aa*v[:,1].square()-2*cc*v[:,0]*v[:,1])/(8*det)
    shape=.5*torch.log(det/(((a*b-c.square()).clamp_min(1e-8)*(d*e-f.square()).clamp_min(1e-8)).sqrt()))
    return (1-torch.exp(-(shift+shape).clamp(min=0,max=30))+1e-6).sqrt().mean()


class Refiner(oldref.Refiner):
    def __init__(self,gated,warm=None):
        super().__init__(gated,warm)
        if warm is not None:
            torch.nn.init.zeros_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)

    def forward(self,bands,anchor,limits):
        d=super().forward(bands).float()
        shift=d[:,:2].tanh()
        xy=anchor[:,:2]+limits[:,None]*shift/shift.norm(dim=1,keepdim=True).clamp_min(1)
        log_axes=anchor[:,2:4]+torch.where(d[:,2:4]>=0,np.log(1.2),-np.log(.8))*d[:,2:4].tanh()
        vector=torch.nn.functional.normalize(anchor[:,4:6]+d[:,4:6],dim=1,eps=.02)
        return torch.cat((xy,log_axes,vector),1)


class Crops(torch.utils.data.Dataset):
    def __init__(self,assets,examples,train,seed,gated):
        self.assets=assets
        self.examples=examples
        self.train=train
        self.gated=gated
        self.rng=np.random.default_rng(seed)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self,i):
        ident,box,initial,truth=self.examples[i]
        x,anchor=oldref.crop(self.assets[ident],box)
        a=oldref.encode(initial,anchor)
        t=oldref.encode(truth,anchor)
        if self.train:
            x[:3]=np.clip(x[:3]*self.rng.uniform(.9,1.1)+self.rng.uniform(-.04,.04),0,1)
            x[:3,x[5]==0]=0
            if self.rng.random()<.5:
                x=x[:,:,::-1]
                a[[0,4]]*=-1
                t[[0,4]]*=-1
            if self.rng.random()<.5:
                x=x[:,::-1,:]
                a[[1,4]]*=-1
                t[[1,4]]*=-1
        return (x if self.gated else x[:3]).copy(),a,np.float32(4/anchor[2]),t


def examples(rows,pred,training=False):
    items=[]
    rng=np.random.default_rng(20261211)
    from score_experiment2_stage2 import ellipse_values,overlap
    for r,ps in zip(rows,pred,strict=True):
        for obj in r["objects"]:
            box=np.asarray(obj["box_xyxy"])
            truth=ellipse_values(obj)
            match=max(ps,key=lambda p:overlap(np.asarray(p["box"]),box),default=None)
            if match is not None and overlap(np.asarray(match["box"]),box)>=.25:
                items.append((r["id"],match["box"],match["ellipse"],truth))
            if training:
                a=truth.copy()
                a[:2]+=rng.uniform(-4,4,2)
                a[2:4]*=rng.uniform(.8,1.2,2)
                a[4]+=rng.uniform(-25,25)
                if a[2]<a[3]:
                    a[2:4]=a[[3,2]]
                    a[4]+=90
                items.append((r["id"],oldref.jitter(box,rng),a,truth))
    return items


def predict_crops(model,x,anchor,limit):
    views=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for dims in oldref.FLIPS:
            a=anchor.clone()
            if -1 in dims:
                a[:,[0,4]]*=-1
            if -2 in dims:
                a[:,[1,4]]*=-1
            y=model(x.flip(dims) if dims else x,a,limit).float()
            if -1 in dims:
                y[:,[0,4]]*=-1
            if -2 in dims:
                y[:,[1,4]]*=-1
            views.append(y)
    return torch.stack(views).mean(0)


@torch.inference_mode()
def refine(model,rows,proposals,assets,score_masks):
    model.eval()
    samples=[]
    for row,predictions in zip(rows,proposals,strict=True):
        for p in predictions:
            x,anchor=oldref.crop(assets[row["id"]],p["box"])
            samples.append((x,anchor,oldref.encode(p["ellipse"],anchor)))
    results=[]
    for i in range(0,len(samples),32):
        chunk=samples[i:i+32]
        x=torch.tensor(np.stack([v[0] for v in chunk]),device="cuda")
        a=torch.tensor(np.stack([v[2] for v in chunk]),device="cuda")
        limit=torch.tensor([4/v[1][2] for v in chunk],device="cuda",dtype=torch.float32)
        values=predict_crops(model,x,a,limit).cpu().numpy()
        results.extend(oldref.decode(v,index[1]) for v,index in zip(values,chunk,strict=True))
    out=[]
    j=0
    for row,predictions in zip(rows,proposals,strict=True):
        batch=[]
        for p in predictions:
            e=results[j]
            prev=np.asarray(p["ellipse"])
            delta=np.asarray(e[:2])-prev[:2]
            e[:2]=(prev[:2]+delta*min(1,4/max(np.linalg.norm(delta),1e-8))).tolist()
            e[2:4]=np.clip(e[2:4],.8*prev[2:4],1.2*prev[2:4]).tolist()
            x,y=np.rint(e[:2]).astype(int)
            if not (0<=x<128 and 0<=y<128 and score_masks[row["id"]][y,x]):
                e=p["ellipse"]
            batch.append(dict(p,ellipse=e))
            j+=1
        out.append(batch)
    return out


def fit(fold,seed,gated,groups,assets,score_masks,proposals,warm,out,epochs=24):
    out.mkdir(exist_ok=True,parents=True)
    file=out/"result.json"
    if file.exists():
        return
    arm="refiner_gated" if gated else "refiner_rgb"
    source=proposals["result"]
    cut=source["threshold"]
    data={ident:x if gated else x[:3] for ident,x in assets.items()}
    tr_items=examples(groups["train"],proposals["train"],training=True)
    va_items=examples(groups["validation"],proposals["validation"])
    assert tr_items and va_items
    torch.manual_seed(seed)
    model=Refiner(gated,warm).cuda().eval()
    tr=b.old.loaders(Crops(assets,tr_items,True,seed,gated),True,seed)
    va=b.old.loaders(Crops(assets,va_items,False,seed,gated),False,seed)
    if gated:
        baseline=Refiner(False,warm).cuda().eval()
        x,a,lim,_=next(iter(va))
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            assert torch.equal(model(x.cuda(),a.cuda(),lim.cuda()),baseline(x[:,:3].cuda(),a.cuda(),lim.cuda()))
        del baseline
    ema=b.old.EMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4)
    lr=b.old.warmup_cosine(optimizer,epochs)
    top=[]; logs=[]
    for epoch in range(1,epochs+1):
        model.train()
        for x,a,lim,t in tr:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=gaussian_loss(model(x.cuda(),a.cuda(),lim.cuda()),t.cuda())
            assert torch.isfinite(value)
            value.backward()
            optimizer.step()
            ema.update()
        lr.step()
        ema.model.eval()
        with torch.inference_mode():
            measures=[(len(x),float(gaussian_loss(predict_crops(ema.model,x.cuda(),a.cuda(),lim.cuda()),t.cuda())))
                      for x,a,lim,t in va]
        loss=sum(n*v for n,v in measures)/sum(n for n,v in measures)
        logs.append(dict(epoch=epoch,validation_loss=loss,eligible=epoch>=b.ELIGIBLE))
        key=(-loss,)
        if epoch>=b.ELIGIBLE and (len(top)<3 or key>top[-1][0]):
            top.append((key,epoch,b.old.checkpoint(ema.model)))
            top.sort(key=lambda t:t[0],reverse=True)
            top=top[:3]
    assert len(top)==3
    best=b.old.mean_state(top)
    torch.save(best,out/"best.pt")
    model.load_state_dict(best,strict=True)
    test=refine(model,groups["test"],source["predictions"],data,score_masks)
    replay=Refiner(gated).cuda()
    replay.load_state_dict(torch.load(out/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    assert refine(replay,groups["test"],source["predictions"],data,score_masks)==test
    for ps,refined in zip(source["predictions"],test,strict=True):
        for raw,p in zip(ps,refined,strict=True):
            original=np.array(raw["ellipse"])
            after=np.array(p["ellipse"])
            assert np.linalg.norm(after[:2]-original[:2])<=4+1e-7
            assert (abs(after[2:4]/original[2:4]-1)<=.2+1e-7).all()
    with (out/"best.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    b.s1.write_json(file,dict(arm=arm,fold=fold,seed=seed,epochs=epochs,best_epochs=[e[1] for e in top],
        validation_history=logs,threshold=cut,threshold_source="arm3_fold_training",test_ids=source["test_ids"],
        predictions=test,test=b.old.evaluate(groups["test"],test,cut),replay_exact=True,best_sha256=digest))
    print("Fixed refiner",fold,arm,seed,[e[1] for e in top],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    native,angles=b.setup(b.OUT)
    score_masks={i:v[2] for i,v in native.items()}
    fixed=b.s1.scene_records(b.s1.FIXED)
    warm=torch.load(b.PRETRAIN/"refiner/pretrain/best.pt",weights_only=True,map_location="cpu")
    for fold in (b.old.FOLDS[:1] if args.smoke else b.old.FOLDS):
        rows,prepared=b.old.prepare(fold,native,angles)
        stats=json.loads((b.OUT/f"{fold.name}_preprocessing.json").read_text())
        assets={r["id"]:b.s1.preprocess(r,native,angles,stats,128)[0][[0,1,2,4,5,6]] for r in fixed}
        for seed in ([0] if args.smoke else range(5)):
            work=b.OUT/("smoke" if args.smoke else "detector")/fold.name/"gated"/f"seed_{seed}"
            result=json.loads((work/"result.json").read_text())
            if args.smoke:
                rows["test"]=rows["validation"]
            assert result["replay_exact"] and result["test_ids"]==[x["id"] for x in rows["test"]]
            model=b.runner_factory("gated",None,None,True).cuda()
            model.load_state_dict(torch.load(work/"best.pt",weights_only=True,map_location="cpu"),strict=True)
            props=dict(result=result)
            for part in ("train","validation"):
                data=b.s2.Windows(rows[part],prepared,"C",False,seed)
                props[part]=b.old.predict_tta(model,b.old.loaders(data,False))
            del model
            for gated,arm in ((False,"refiner_rgb"),(True,"refiner_gated")):
                fit(fold.name,seed,gated,rows,assets,score_masks,props,warm,
                    b.OUT/("smoke_refiner" if args.smoke else "refiner")/fold.name/arm/f"seed_{seed}",
                    12 if args.smoke else 24)


if __name__=="__main__":
    main()


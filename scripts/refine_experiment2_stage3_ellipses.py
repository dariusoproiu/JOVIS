"""Train an oriented-ellipse crop refiner and replay its end-to-end predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.models import resnet18

import run_experiment2_stage1 as s1
from pretrain_experiment2_stage3_rgb import EMA,EXP2,OUT,loaders,rgb_rows,split
from run_experiment2_stage3 import FOLDS,FLIPS,JovisDetector,checkpoint,mean_state,predict_tta,prepare,evaluate
from run_experiment2_warmup import configure,warmup_cosine
from score_experiment2_stage2 import Ranked,ellipse_values,overlap

CROP=96
COORDS=np.linspace(-.5+.5/CROP,.5-.5/CROP,CROP,dtype=np.float32)


def crop(bands,box):
    box=np.asarray(box)
    cx,cy=(box[:2]+box[2:])/2
    extent=max(float(max(box[2:]-box[:2]))*1.35,12)
    gx,gy=np.meshgrid(np.float32(cx)+np.float32(extent)*COORDS,np.float32(cy)+np.float32(extent)*COORDS)
    values=np.stack([cv2.remap(b,gx,gy,cv2.INTER_LINEAR if i<3 else cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT) for i,b in enumerate(bands)])
    return values,(float(cx),float(cy),extent)


def encode(ellipse,anchor):
    x,y,a,b,theta=ellipse
    cx,cy,size=anchor
    t=np.deg2rad(2*theta)
    return np.array([(x-cx)/size,(y-cy)/size,np.log(a/size),np.log(b/size),np.sin(t),np.cos(t)],np.float32)


def decode(values,anchor):
    x,y,a,b,s,c=values.tolist()
    cx,cy,size=anchor
    axes=np.exp(np.clip([a,b],-5,.2))*size
    angle=np.rad2deg(np.arctan2(s,c))/2
    if axes[1]>axes[0]:
        axes=axes[::-1]
        angle+=90
    return [cx+x*size,cy+y*size,float(axes[0]),float(axes[1]),angle%180]


def jitter(box,rng):
    box=np.asarray(box,dtype=float)
    width=box[2:]-box[:2]
    center=(box[2:]+box[:2])/2+rng.uniform(-.16,.16,2)*width
    width*=rng.uniform(.72,1.30,2)
    return np.r_[center-width/2,center+width/2]


def covariance(p):
    xy=p[:,:2]
    a,b=p[:,2:4].clamp(-5,1).exp().square().unbind(1)
    v=F.normalize(p[:,4:6],dim=1,eps=.02)
    s,c=v.unbind(1)
    u=(a+b)/8
    w=(a-b)/8
    return xy,u+w*c,u-w*c,w*s


def loss_fn(p,t):
    p,t=p.float(),t.float()
    x,a,b,c=covariance(p)
    y,d,e,f=covariance(t)
    v=x-y
    aa,bb,cc=(a+d)/2,(b+e)/2,(c+f)/2
    det=(aa*bb-cc.square()).clamp_min(1e-8)
    shift=(bb*v[:,0].square()+aa*v[:,1].square()-2*cc*v[:,0]*v[:,1])/(8*det)
    shape=.5*torch.log(det/(((a*b-c.square()).clamp_min(1e-8)*(d*e-f.square()).clamp_min(1e-8)).sqrt()))
    hellinger=(1-torch.exp(-(shift+shape).clamp(min=0,max=30))+1e-6).sqrt()
    return F.smooth_l1_loss(p,t)+.5*hellinger.mean()


class Refiner(nn.Module):
    def __init__(self,gated,warm=None):
        super().__init__()
        self.rgb=resnet18(weights=None)
        self.rgb.fc=nn.Identity()
        self.head=nn.Linear(512,6)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.,0.,-1.,-1.4,0.,1.]))
        if warm is not None:
            self.load_state_dict(warm,strict=True)
        self.gated=gated
        if gated:
            self.ch4=nn.Sequential(nn.Conv2d(3,24,5,4,2),nn.GroupNorm(6,24),nn.SiLU(),
                nn.Conv2d(24,48,3,2,1),nn.GroupNorm(8,48),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.projection=nn.Linear(48,512,bias=False)
            self.gate=nn.Linear(512+48+1,512)
            nn.init.zeros_(self.projection.weight)
            nn.init.constant_(self.gate.bias,-2.)

    def forward(self,bands):
        rgb=self.rgb(bands[:,:3].contiguous())
        if self.gated:
            methane=self.ch4(bands[:,3:].contiguous())
            validity=bands[:,5:].mean((2,3)).to(rgb.dtype)
            methane=methane.to(rgb.dtype)
            blend=self.gate(torch.cat((rgb,methane,validity),1)).sigmoid()*validity
            rgb=rgb+blend*self.projection(methane)
        return self.head(rgb)


class CropData(Dataset):
    def __init__(self,assets,examples,train,seed,jitter_boxes=True):
        self.assets=assets
        self.examples=examples
        self.train=train
        self.jitter_boxes=jitter_boxes
        self.rng=np.random.default_rng(seed)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self,index):
        ident,box,target=self.examples[index]
        bands=self.assets[ident]
        if isinstance(bands,Path):
            bands=cv2.cvtColor(cv2.imread(str(bands)),cv2.COLOR_BGR2RGB).transpose(2,0,1).astype(np.float32)/255
        coords=jitter(box,self.rng) if self.train and self.jitter_boxes else box
        values,anchor=crop(bands,coords)
        y=encode(target,anchor)
        if self.train:
            values[:3]=np.clip(values[:3]*self.rng.uniform(.9,1.1)+self.rng.uniform(-.04,.04),0,1)
            if values.shape[0]>3:
                values[:3,values[-1]==0]=0
            if self.rng.random()<.5:
                values=values[:,:,::-1]
                y[[0,4]]*=-1
            if self.rng.random()<.5:
                values=values[:,::-1,:]
                y[[1,4]]*=-1
        return values.copy(),y


def rgb_pretrain():
    dest=OUT/"refiner/pretrain"
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/"best.pt"
    log=dest/"training.json"
    if file.exists() and log.exists():
        return
    path,rows=rgb_rows("rgb_precise_consensus")
    groups=split(rows)
    assets={r["id"]:path/r["image"] for r in rows}
    examples=[[(r["id"],o["box_xyxy"],ellipse_values(o)) for r in group for o in r["objects"]] for group in groups]
    assert not {r["orbit"] for r in rows}&EXP2
    torch.manual_seed(0)
    model=Refiner(False).cuda()
    ema=EMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4)
    lr=warmup_cosine(optimizer,16)
    tr,va=[loaders(CropData(assets,e,i==0,0),i==0,workers=4) for i,e in enumerate(examples)]
    best=float("inf")
    history=[]
    best_epoch=0
    for epoch in range(1,17):
        model.train()
        for bands,y in tr:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=loss_fn(model(bands.cuda()),y.cuda())
            assert torch.isfinite(value)
            value.backward()
            optimizer.step()
            ema.update()
        lr.step()
        with torch.no_grad():
            val=np.mean([float(loss_fn(ema.model(x.cuda()),y.cuda())) for x,y in va])
        history.append(float(val))
        if val<best:
            best=val
            best_epoch=epoch
            torch.save(ema.model.state_dict(),file)
        print("Refiner RGB pretrain",epoch,"val",round(val,4),flush=True)
        if epoch>=6 and epoch-best_epoch>=4:
            break
    s1.write_json(log,dict(history=history,best_epoch=best_epoch,train_objects=len(examples[0]),validation_objects=len(examples[1]),
        train_flybys=sorted({r["orbit"] for r in groups[0]}),validation_flybys=sorted({r["orbit"] for r in groups[1]})))


def examples_from_proposals(rows,predictions):
    output=[]
    for row,preds in zip(rows,predictions,strict=True):
        for obj in row["objects"]:
            box=np.asarray(obj["box_xyxy"])
            value=max(preds,key=lambda p:overlap(np.asarray(p["box"]),box),default=None)
            if value is not None and overlap(np.asarray(value["box"]),box)>=.25:
                output.append((row["id"],value["box"],ellipse_values(obj)))
            output.append((row["id"],box,ellipse_values(obj)))
    return output


@torch.inference_mode()
def refine(model,rows,predictions,assets,scopes):
    model.eval()
    pairs=[]
    all_crops=[]
    for row,ps in zip(rows,predictions,strict=True):
        for p in ps:
            bands,anchor=crop(assets[row["id"]],p["box"])
            all_crops.append(bands)
            pairs.append(anchor)
    pred_values=[]
    for i in range(0,len(all_crops),32):
        x=torch.from_numpy(np.stack(all_crops[i:i+32])).cuda()
        views=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for dims in FLIPS:
                y=model(x.flip(dims) if dims else x).float()
                if -1 in dims:
                    y[:,[0,4]]*=-1
                if -2 in dims:
                    y[:,[1,4]]*=-1
                views.append(y)
        pred_values.extend(torch.stack(views).mean(0).cpu().numpy())
    assert len(pred_values)==len(pairs)
    refined=[]
    j=0
    for row,ps in zip(rows,predictions,strict=True):
        new=[]
        score=scopes[row["id"]]
        for p in ps:
            ellipse=decode(pred_values[j],pairs[j])
            x,y=np.rint(ellipse[:2]).astype(int)
            if not (0<=x<128 and 0<=y<128 and score[y,x]):
                ellipse=p["ellipse"]
            new.append(dict(p,ellipse=ellipse))
            j+=1
        refined.append(new)
    return refined


def fine_tune(fold,seed,gated,rows,assets,scopes,proposals,warm,out):
    out.mkdir(exist_ok=True,parents=True)
    result=out/"result.json"
    if result.exists():
        return
    name="refiner_gated" if gated else "refiner_rgb"
    source=proposals["result"]
    cut=source["threshold"]
    data={ident:x if gated else x[:3] for ident,x in assets.items()}
    examples=examples_from_proposals(rows["train"],proposals["train"])
    torch.manual_seed(seed)
    model=Refiner(gated,warm).cuda().eval()
    if gated:
        baseline=Refiner(False,warm).cuda().eval()
        sample=crop(data[examples[0][0]],examples[0][1])[0]
        x=torch.tensor(sample[None]).cuda()
        with torch.no_grad():
            assert torch.equal(model(x),baseline(x[:,:3]))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                assert torch.equal(model(x),baseline(x[:,:3])), "mixed-precision refiner initialization"
        del baseline
    ema=EMA(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4)
    epochs=24
    schedule=warmup_cosine(optimizer,epochs)
    tr=loaders(CropData(data,examples,True,seed),True,seed)
    top=[]
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        for x,y in tr:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=loss_fn(model(x.cuda()),y.cuda())
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            ema.update()
        schedule.step()
        pred=refine(ema.model,rows["validation"],proposals["validation"],data,scopes)
        ap=Ranked(rows["validation"],pred,cut,"ellipse").metrics()["ap50"]
        history.append(ap)
        k=(ap,-epoch)
        if len(top)<3 or k>top[-1][:2]:
            top.append((*k,checkpoint(ema.model)))
            top.sort(key=lambda t:t[:2],reverse=True)
            top=top[:3]
    best=mean_state(top)
    torch.save(best,out/"best.pt")
    model.load_state_dict(best,strict=True)
    test=refine(model,rows["test"],source["predictions"],data,scopes)
    replay=Refiner(gated).cuda()
    replay.load_state_dict(torch.load(out/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    assert refine(replay,rows["test"],source["predictions"],data,scopes)==test
    with (out/"best.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    s1.write_json(result,dict(arm=name,fold=fold,seed=seed,epochs=epochs,best_epochs=[-r[1] for r in top],
        validation_history=history,threshold=cut,threshold_source="arm3_fold_training",test_ids=source["test_ids"],
        predictions=test,test=evaluate(rows["test"],test,cut),replay_exact=True,best_sha256=digest))
    print("Refiner complete",fold,name,seed,round(Ranked(rows["test"],test,cut,"ellipse").metrics()["ap50"],4),flush=True)


def downstream():
    import run_experiment2_stage2 as s2
    fixed=s1.scene_records(s1.FIXED)
    native=s1.read_arrays(fixed)
    angles=json.loads((s1.OUT/"angles.json").read_text())
    warm=torch.load(OUT/"refiner/pretrain/best.pt",weights_only=True,map_location="cpu")
    for fold in FOLDS:
        rows,prepared=prepare(fold,native,angles)
        stats=json.loads((OUT/f"{fold.name}_preprocessing.json").read_text())
        assets={r["id"]:s1.preprocess(r,native,angles,stats,128)[0][[0,1,2,4,5,6]] for r in fixed}
        for seed in range(5):
            work=OUT/"detector"/fold.name/"gated"/f"seed_{seed}"
            result=json.loads((work/"result.json").read_text())
            assert result["replay_exact"] and result["test_ids"]==[r["id"] for r in rows["test"]]
            dest=OUT/"refiner"/fold.name
            paths=[dest/a/f"seed_{seed}" for a in ("refiner_rgb","refiner_gated")]
            if all((path/"result.json").exists() for path in paths):
                continue
            model=JovisDetector("gated",replay=True).cuda()
            model.load_state_dict(torch.load(work/"best.pt",weights_only=True,map_location="cpu"),strict=True)
            proposals=dict(result=result)
            for part in ("train","validation"):
                proposals[part]=predict_tta(model,loaders(s2.Windows(rows[part],prepared,"C",False,seed),False))
            del model
            for gated,path in zip((False,True),paths,strict=True):
                fine_tune(fold.name,seed,gated,rows,assets,{k:v[2] for k,v in native.items()},proposals,warm,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain-only",action="store_true")
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    rgb_pretrain()
    if not args.pretrain_only:
        downstream()


if __name__=="__main__":
    main()


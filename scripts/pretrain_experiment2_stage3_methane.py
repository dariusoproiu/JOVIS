"""Fold-disjoint methane SSL using Experiment 3's measured inputs."""
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import run_experiment2_stage1 as s1
from pretrain_experiment2_stage3_rgb import OUT
from run_experiment2_warmup import configure, warmup_cosine

SSL=s1.DATA/"methane_candidate_v6/rgb_to_methane"


class MethaneEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages=nn.ModuleList()
        for cin,cout,stride in ((3,32,4),(32,64,2),(64,96,2)):
            self.stages.append(nn.Sequential(nn.Conv2d(cin,cout,5 if stride==4 else 3,stride,
                2 if stride==4 else 1,bias=False),nn.GroupNorm(8,cout),nn.SiLU(),
                nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.GroupNorm(8,cout),nn.SiLU()))

    def forward(self,bands):
        valid=bands[:,2:3]
        x=bands
        out=[]
        for layer in self.stages:
            x=layer(x)
            v=F.avg_pool2d(valid,valid.shape[-1]//x.shape[-1])
            x=x*v
            out.append((x,v))
        return out


class MaskedTask(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=MethaneEncoder()
        self.head=nn.Sequential(nn.Conv2d(32+64+96,48,3,padding=1),nn.GroupNorm(8,48),nn.SiLU(),nn.Conv2d(48,4,1))

    def forward(self,bands):
        levels=self.encoder(bands)
        shape=levels[0][0].shape[-2:]
        out=self.head(torch.cat([F.interpolate(x,shape,mode="nearest") for x,_ in levels],1))
        return F.interpolate(out.float(),bands.shape[-2:],mode="bilinear",align_corners=False)


def unit(lat,lon):
    a,b=np.radians([lat,lon])
    return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])


def angle(row,catalog):
    index=int(row["catalog_index"])
    name=row["pair"].split("__")[0]
    label=Path("data/phase4/labels")/(name+".LBL")
    if index<0 or not label.is_file():
        return None
    data=label.read_text(errors="ignore")
    values=[re.search(rf"^{key}\s*=\s*\"?([-\d.eE+]+)",data,re.M) for key in
            ("SPACECRAFT_ALTITUDE","SUB_SPACECRAFT_LATITUDE","SUB_SPACECRAFT_LONGITUDE")]
    if not all(values):
        return None
    altitude,lat,lon=[float(m[1]) for m in values]
    point=catalog[index]
    assert int(point["perijove"])==int(row["orbit"])
    up=unit(point["lat"],point["lon"])
    vector=(71492+altitude)*unit(lat,lon)-71492*up
    value=float(np.degrees(np.arccos(np.clip(up@vector/np.linalg.norm(vector),-1,1))))
    return value if math.isfinite(value) and 0<=value<90 else None


def load():
    with (SSL/"manifest.csv").open(newline="",encoding="utf-8-sig") as file:
        rows=list(csv.DictReader(file))
    catalog=json.loads(Path("data/phase5/catalog/JVH_vortices.json").read_text())
    assert len(rows)==695
    out=[]
    for row in rows:
        a=angle(row,catalog)
        out.append(dict(row,orbit=int(row["orbit"]),angle=a))
    return out


def train_fold(fold,rows,epochs):
    dest=OUT/"methane_ssl"/fold.name
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/"encoder.pt"
    log=dest/"provenance.json"
    if file.is_file() and log.is_file():
        return
    split=s1.scene_records(fold)
    forbidden={r["orbit"] for r in split if r["split"] in ("validation","test")}
    safe=[r for r in rows if r["orbit"] not in forbidden]
    chosen=[r for r in safe if r["angle"] is not None]
    flybys={r["orbit"] for r in chosen}
    assert flybys.isdisjoint(forbidden) and len(chosen)>100
    raw=[]; valid=[]; angle_by_id={}; keyed={}
    # Fit only on the admitted external pretraining windows. The paired fine-tuning
    # runner fits its own regression using that fold's paired training windows.
    for i,r in enumerate(chosen):
        key=r["patch_path"]
        with np.load(SSL/key,allow_pickle=False) as z:
            x=z["observed"].astype(np.float32)
            m=z["valid_mask"].astype(bool)
        assert np.isfinite(x[:,m]).all() and m.any()
        x=np.where(m,x,0)
        raw.append(x)
        valid.append(m)
        keyed[key]=(x,m,m)
        angle_by_id[key]={"angle_deg":r["angle"]}
    fit=s1.fit([dict(id=r["patch_path"],orbit=r["orbit"]) for r in chosen],keyed,angle_by_id)
    triples=[]; targets=[]
    for r in chosen:
        key=r["patch_path"]
        x,m,_=keyed[key]
        local=s1.preprocess(dict(id=key),keyed,angle_by_id,fit,128)[0]
        triples.append(local[[4,5,6]])
        targets.append(local[[4,0,1,2]])
    dataset=TensorDataset(torch.tensor(np.stack(triples)),torch.tensor(np.stack(targets)))
    loader=DataLoader(dataset,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    model=MaskedTask().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4)
    schedule=warmup_cosine(optimizer,epochs)
    mask_rng=torch.Generator(device="cuda").manual_seed(20261211)
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for x,y in loader:
            x,y=x.cuda(),y.cuda()
            v=x[:,2:3]>0
            patches=torch.rand((len(x),1,16,16),generator=mask_rng,device="cuda")<.28
            hidden=F.interpolate(patches.float(),size=(128,128),mode="nearest").bool() & v
            seen=v&~hidden
            encoded=x*seen
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model(encoded)
                methane=F.smooth_l1_loss(pred[:,:1][hidden],y[:,:1][hidden])
                rgb=F.smooth_l1_loss(pred[:,1:][v.expand_as(pred[:,1:])],y[:,1:][v.expand_as(pred[:,1:])])
                loss=methane+.3*rgb
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        if epoch%10==0 or epoch==epochs:
            print("Methane SSL",fold.name,epoch,"loss",history[-1],"cohort",len(chosen),flush=True)
    torch.save(model.encoder.state_dict(),file)
    s1.write_json(log,dict(total=len(rows),flyby_excluded=len(rows)-len(safe),angle_excluded=len(safe)-len(chosen),
        used=len(chosen),used_ids=[r["patch_path"] for r in chosen],train_flybys=sorted(flybys),
        forbidden_flybys=sorted(forbidden),omitted_missing_angle=[r["patch_path"] for r in safe if r["angle"] is None],
        epochs=epochs,normalization=fit,loss=history,
        params=sum(v.numel() for v in model.encoder.parameters())))


def main():
    configure()
    rows=load()
    print("Experiment 3 angle-complete:",sum(r["angle"] is not None for r in rows),"of",len(rows),flush=True)
    for f in sorted((s1.DATA/"paired_flyby_folds").glob("fold_*")):
        train_fold(f,rows,45)


if __name__=="__main__":
    main()


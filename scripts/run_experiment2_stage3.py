"""Train and replay all four JOVIS-CH4 arms on the four prescribed folds."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import math
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import run_experiment2_stage1 as s1
import run_experiment2_stage2 as s2
from pretrain_experiment2_stage3_rgb import EMA, EXP2, OUT, loaders
from pretrain_experiment2_stage3_methane import MethaneEncoder
from run_experiment2_warmup import ExpandedStem, configure,warmup_cosine
from score_experiment2_stage2 import Ranked

ARMS=("RGB","early","gated")
FOLDS=tuple(sorted((s1.DATA/"paired_flyby_folds").glob("fold_*")))
FLIPS=((),(-1,),(-2,),(-2,-1))


class JovisDetector(s2.DenseDetector):
    def __init__(self,arm,rgb=None,ssl=None,replay=False):
        super().__init__("convnext_tiny",0,pretrained=rgb is None and not replay)
        self.arm=arm
        if rgb is not None:
            self.load_state_dict(rgb,strict=True)
        if arm=="early":
            self.encoder.features[0][0]=ExpandedStem(self.stem,3)
        if arm=="gated":
            self.methane=MethaneEncoder()
            if ssl is not None:
                self.methane.load_state_dict(ssl,strict=True)
            self.projections=nn.ModuleList(nn.Conv2d(c,64,1) for c in (32,64,96))
            self.gates=nn.ModuleList(nn.Conv2d(64+c+1,64,1) for c in (32,64,96))
            for proj,gate in zip(self.projections,self.gates,strict=True):
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                nn.init.constant_(gate.bias,-2.)

    def forward(self,bands,drop=False):
        rgb=(bands[:,:3]-self.mean)/self.std
        if self.arm=="early":
            rgb=torch.cat((rgb,bands[:,3:]),1)
        x=rgb.contiguous()
        levels=[]
        for i,layer in enumerate(self.encoder.features):
            x=layer(x)
            if i%2:
                levels.append(self.lateral[len(levels)](x))
        if self.arm=="gated" and not drop:
            methane=self.methane(bands[:,3:].contiguous())
            for i,(features,valid) in enumerate(methane):
                dtype=levels[i].dtype
                features,valid=features.to(dtype),valid.to(dtype)
                gate=self.gates[i](torch.cat((levels[i],features,valid),1)).sigmoid()
                levels[i]=levels[i]+(gate*valid)*self.projections[i](features)
        top=levels[-1]
        for i in range(2,-1,-1):
            top=self.smooth[i](levels[i]+F.interpolate(top,levels[i].shape[-2:],mode="nearest"))
        return F.interpolate(self.head(top).float(),(s2.SIZE,s2.SIZE),mode="bilinear",align_corners=False)


@torch.inference_mode()
def predict_tta(model,loader,missing=False):
    model.eval()
    out=[]
    for bands,_,masks in loader:
        x=bands.cuda(non_blocking=True)
        if missing:
            x[:,3:]=0
        maps=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for dims in FLIPS:
                view=x.flip(dims) if dims else x
                raw=model(view).sigmoid()
                maps.append(raw.flip(dims) if dims else raw)
        combined=torch.stack(maps).mean(0).cpu().numpy()
        out.extend(s2.decode(p[0],p[1],s) for p,s in zip(combined,masks.numpy(),strict=True))
    return out


def starter(weights):
    rgbpath=OUT/"pretrain_rgb_15flyby/best_rgb_fpn.pt"
    log=OUT/"pretrain_rgb_15flyby/training.json"
    if not rgbpath.is_file() and not log.is_file():
        # A caller may use this explicitly only when the staged RGB cohort is absent.
        if (s1.DATA/"rgb_candidate_v9/rgb_geometry/stage3_disjoint_manifest.jsonl").exists():
            raise FileNotFoundError("The disjoint Jupiter RGB cohort exists; its pretraining must finish first")
        return None
    data=json.loads(log.read_text())
    assert data["complete"] and (set(data["train_flybys"])|set(data["validation_flybys"])).isdisjoint(EXP2)
    return torch.load(rgbpath,weights_only=True,map_location="cpu") if weights else data


def prepare(fold,train_data,geometry):
    rows=s1.scene_records(fold)
    groups={p:[r for r in rows if r["split"]==p] for p in s1.PARTS}
    flybys=[{r["orbit"] for r in groups[p]} for p in s1.PARTS]
    assert set.union(*flybys)==EXP2 and all(not a&b for i,a in enumerate(flybys) for b in flybys[i+1:])
    assert len({r["id"] for r in rows})==81
    stats=s1.fit(groups["train"],train_data,geometry)
    s1.write_json(OUT/f"{fold.name}_preprocessing.json",stats)
    prepared={r["id"]:(*s1.preprocess(r,train_data,geometry,stats,s2.SIZE),s2.targets(r)) for r in rows}
    return groups,prepared


def mean_state(top):
    states=[record[2] for record in top]
    return {key:torch.stack([s[key] for s in states]).mean(0) if value.is_floating_point() else value
            for key,value in states[0].items()}


def evaluate(rows,predictions,cut):
    return {kind:Ranked(rows,predictions,cut,kind).metrics() for kind in ("box","ellipse")}


def checkpoint(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def fit(fold,arm,seed,groups,prepared,rgb,ssl,epochs,out):
    out.mkdir(exist_ok=True,parents=True)
    file=out/"result.json"
    if file.exists():
        return
    variant="A" if arm=="RGB" else "C"
    sets={p:s2.Windows(rows,prepared,variant,p=="train",seed) for p,rows in groups.items()}
    batches={p:loaders(ds,p=="train",seed) for p,ds in sets.items()}
    clean=loaders(s2.Windows(groups["train"],prepared,variant,False,seed),False)
    torch.manual_seed(seed)
    model=JovisDetector(arm,rgb,ssl).cuda().eval()
    if arm!="RGB":
        torch.manual_seed(seed)
        ref=JovisDetector("RGB",rgb).cuda().eval()
        sample=next(iter(batches["validation"]))[0].cuda()
        with torch.no_grad():
            assert torch.equal(ref(sample[:,:3].contiguous()),model(sample)),(fold,arm,seed)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                assert torch.equal(ref(sample[:,:3].contiguous()),model(sample)),(fold,arm,seed,"bf16")
        del ref
    torch.manual_seed(seed)
    ema=EMA(model)
    optimizer=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=7e-5),
        dict(params=[v for n,v in model.named_parameters() if not n.startswith("encoder.")],lr=4e-4)])
    schedule=warmup_cosine(optimizer,max(6,epochs))
    total_steps=epochs*len(batches["train"])
    dropout=np.zeros(total_steps,dtype=bool)
    if arm=="gated":
        chosen=np.random.default_rng(seed+300).choice(np.arange(2,total_steps),size=round(total_steps*.25),replace=False)
        dropout[chosen]=True
    top=[]
    history=[]
    proof={}
    steps=0
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train()
        loss_log=[]
        for bands,targets,masks in batches["train"]:
            z,y,v=bands.cuda(non_blocking=True),targets.cuda(non_blocking=True),masks.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=s2.loss_fn(model(z,bool(dropout[steps])),y,v)
            assert torch.isfinite(value)
            value.backward()
            if arm=="gated" and steps==0:
                norms=[float(layer.weight.grad.norm()) for layer in model.projections]
                assert min(norms)>0 and all(math.isfinite(x) for x in norms)
                proof["step1_projection_l2"]=norms
            if arm=="gated" and steps==1:
                norms=[float(layer[0].weight.grad.norm()) for layer in model.methane.stages]
                assert min(norms)>0 and all(math.isfinite(x) for x in norms)
                proof["step2_encoder_l2"]=norms
            if arm=="early" and steps==0:
                norms=model.stem.weight.grad[:,3:].square().sum((0,2,3)).sqrt().tolist()
                assert min(norms)>0
                proof["step1_extra_input_l2"]=norms
            optimizer.step()
            ema.update()
            steps+=1
            loss_log.append(value.detach())
        schedule.step()
        pred=predict_tta(ema.model,batches["validation"])
        ap=Ranked(groups["validation"],pred,.1,"ellipse").metrics()["ap50"]
        history.append(dict(epoch=epoch,loss=float(torch.stack(loss_log).mean()),validation_ellipse_ap50=ap))
        candidate=(ap,-epoch)
        if len(top)<3 or candidate>top[-1][:2]:
            top.append((*candidate,checkpoint(ema.model)))
            top.sort(key=lambda e:e[:2],reverse=True)
            top=top[:3]
        if epoch%20==0 or epoch==epochs:
            print("JOVIS",fold,arm,seed,"epoch",epoch,"val",round(ap,4),"sec",round(time.monotonic()-start,1),flush=True)
    best=mean_state(top)
    torch.save(best,out/"best.pt")
    model.load_state_dict(best,strict=True)
    pred_train=predict_tta(model,clean)
    rank=Ranked(groups["train"],pred_train,.1,"ellipse")
    cut=max(s2.CUTS,key=lambda c:(rank.metrics(cut=c)["f1"],c))
    validation=predict_tta(model,batches["validation"])
    result=dict(fold=fold,arm=arm,seed=seed,epochs=epochs,best_epochs=[-e[1] for e in top],history=history,
        validation_ellipse_ap50=Ranked(groups["validation"],validation,cut,"ellipse").metrics()["ap50"],
        threshold=cut,threshold_source="paired_train_unaugmented",test_ids=[r["id"] for r in groups["test"]],
        step_zero_exact=True,gradient_proof=proof,dropout_steps=int(dropout.sum()),optimizer_steps=steps)
    test=predict_tta(model,batches["test"])
    result["predictions"]=test
    result["test"]=evaluate(groups["test"],test,cut)
    missing=predict_tta(model,batches["test"],True) if arm=="gated" else None
    del model,ema,optimizer
    replay=JovisDetector(arm,replay=True).cuda()
    replay.load_state_dict(torch.load(out/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    assert predict_tta(replay,batches["test"])==test
    if missing is not None:
        assert predict_tta(replay,batches["test"],True)==missing
        s1.write_json(out/"missing.json",dict(result,arm="missing",predictions=missing,
            test=evaluate(groups["test"],missing,cut),replay_exact=True))
    with (out/"best.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    s1.write_json(file,dict(result,replay_exact=True,best_sha256=digest,seconds=round(time.monotonic()-start,1)))
    print("JOVIS complete",fold,arm,seed,round(result["test"]["ellipse"]["ap50"],4),
          round(time.monotonic()-start,1),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    rgb=starter(True)
    fixed=s1.scene_records(s1.FIXED)
    arrays=s1.read_arrays(fixed)
    geometry=json.loads((s1.OUT/"angles.json").read_text())
    for fold in (FOLDS[:1] if args.smoke else FOLDS):
        groups,prepared=prepare(fold,arrays,geometry)
        path=OUT/"methane_ssl"/fold.name
        meta=json.loads((path/"provenance.json").read_text())
        forbidden={r["orbit"] for part in ("validation","test") for r in groups[part]}
        assert set(meta["train_flybys"]).isdisjoint(forbidden) and set(meta["forbidden_flybys"])==forbidden
        ssl=torch.load(path/"encoder.pt",weights_only=True,map_location="cpu")
        if args.smoke:
            groups["test"]=groups["validation"]
        for seed in ([0] if args.smoke else range(5)):
            for arm in ARMS:
                fit(fold.name,arm,seed,groups,prepared,rgb,ssl,2 if args.smoke else 80,
                    OUT/("smoke" if args.smoke else "detector")/fold.name/arm/f"seed_{seed}")


if __name__=="__main__":
    main()


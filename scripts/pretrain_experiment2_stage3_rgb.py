"""Disjoint Jupiter RGB training and frozen paired transfer for Stage 3."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import run_experiment2_stage1 as s1
import run_experiment2_stage2 as s2
from run_experiment2_warmup import configure, warmup_cosine
from score_experiment2_stage2 import Ranked

OUT=Path("outputs/experiment_2_stage3")
RGB=s1.DATA/"rgb_candidate_v9"
EXP2={27,28,29,30,31,32,33,34,36}
RGB_ALLOWED=set(range(13,27))|{35}
VALIDATION={17,25}


def rgb_rows(cohort):
    path=RGB/cohort
    with (path/"stage3_disjoint_manifest.jsonl").open(encoding="utf-8") as file:
        rows=[json.loads(line) for line in file]
    flybys={r["orbit"] for r in rows}
    assert flybys==RGB_ALLOWED and flybys.isdisjoint(EXP2)
    return path,rows


def split(rows):
    train=[r for r in rows if r["orbit"] not in VALIDATION]
    val=[r for r in rows if r["orbit"] in VALIDATION]
    a,b={r["orbit"] for r in train},{r["orbit"] for r in val}
    assert len(a)==13 and b==VALIDATION and not a&b and not (a|b)&EXP2
    return train,val


def scaled_record(row):
    scale=128/row["width"]
    objects=[]
    for obj in row["objects"]:
        e=obj["ellipse"]
        objects.append(dict(obj,box_xyxy=(np.asarray(obj["box_xyxy"])*scale).tolist(),
            polygon=(np.asarray(obj["polygon"])*scale).tolist(),
            ellipse=dict(e,center_xy=(np.asarray(e["center_xy"])*scale).tolist(),
                         semiaxes=(np.asarray(e["semiaxes"])*scale).tolist(),
                         apparent_area_px2=e["apparent_area_px2"]*scale**2)))
    return dict(row,objects=objects)


class RGBWindows(Dataset):
    def __init__(self,path,rows,training):
        self.path=path
        self.rows=rows
        self.scaled=[scaled_record(r) for r in rows]
        self.training=training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        rgb=cv2.cvtColor(cv2.imread(str(self.path/row["image"])),cv2.COLOR_BGR2RGB)
        mask=cv2.imread(str(self.path/row["score_mask"]),cv2.IMREAD_GRAYSCALE)
        rgb=cv2.resize(rgb,(s2.SIZE,s2.SIZE),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        mask=cv2.resize(mask,(s2.SIZE,s2.SIZE),interpolation=cv2.INTER_NEAREST)>0
        target=s2.targets(self.scaled[index])
        if self.training:
            rng=torch.rand(7).tolist()
            rgb=np.clip((rgb-.5)*(.65+.7*rng[0])+.5+(rng[1]-.5)*.24,0,1)**(.72+.56*rng[2])
            rgb=np.clip(rgb*np.asarray([.87+.26*rng[3],.87+.26*rng[4],1],np.float32),0,1)
            if rng[5]<.5:
                rgb,mask,target=rgb[:,::-1],mask[:,::-1],target[:,:,::-1]
            if rng[6]<.5:
                rgb,mask,target=rgb[::-1,:],mask[::-1,:],target[:,::-1,:]
        return rgb.transpose(2,0,1).copy(),target.copy(),mask.copy()


class EMA:
    def __init__(self,model,decay=.99):
        self.model=deepcopy(model).eval().requires_grad_(False)
        self.decay=decay
        self.target=list(self.model.parameters())
        self.source=list(model.parameters())
        self.target_buf=list(self.model.buffers())
        self.source_buf=list(model.buffers())

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.target,self.source,1-self.decay)
        for target,source in zip(self.target_buf,self.source_buf,strict=True):
            target.copy_(source)


def loaders(ds,shuffle,seed=0,workers=0):
    return DataLoader(ds,batch_size=8,shuffle=shuffle,pin_memory=True,num_workers=workers,
                      persistent_workers=bool(workers),generator=torch.Generator().manual_seed(seed))


def train(epochs,patience,initialize=None,checkpoint_name="best_rgb_fpn.pt"):
    path,rows=rgb_rows("rgb_geometry")
    a,b=split(rows)
    out=OUT/"pretrain_rgb_15flyby"
    out.mkdir(exist_ok=True,parents=True)
    file=out/checkpoint_name
    log=out/"training.json"
    if file.exists() and log.exists() and json.loads(log.read_text()).get("complete"):
        return file
    torch.manual_seed(0)
    model=s2.DenseDetector("convnext_tiny",0,True).cuda() if initialize is None else initialize()
    ema=EMA(model)
    optim=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=1e-4),
        dict(params=[v for n,v in model.named_parameters() if not n.startswith("encoder.")],lr=5e-4)])
    schedule=warmup_cosine(optim,max(epochs,6))
    train_data=RGBWindows(path,a,True)
    validation=RGBWindows(path,b,False)
    tr,va=loaders(train_data,True,workers=4),loaders(validation,False,workers=4)
    maximum=-1
    history=[]
    best_epoch=0
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for rgb,target,score in tr:
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=s2.loss_fn(model(rgb.cuda(non_blocking=True)),target.cuda(non_blocking=True),score.cuda(non_blocking=True))
            if not torch.isfinite(value):
                raise ValueError("Nonfinite pretraining loss")
            value.backward()
            optim.step()
            ema.update()
            losses.append(value.detach())
        schedule.step()
        pred=s2.predict(ema.model,va)
        scores=Ranked(validation.scaled,pred,.1,"ellipse").metrics()
        record=dict(epoch=epoch,loss=float(torch.stack(losses).mean()),ellipse_ap50=scores["ap50"],
                    seconds=round(time.monotonic()-start,1))
        history.append(record)
        print("RGB pretrain",record,flush=True)
        if scores["ap50"]>maximum:
            maximum=scores["ap50"]
            best_epoch=epoch
            s2.atomic_checkpoint(ema.model,file)
        s1.write_json(log,dict(history=history,best_epoch=best_epoch,complete=False))
        if epoch>=6 and epoch-best_epoch>=patience:
            break
    s1.write_json(log,dict(history=history,best_epoch=best_epoch,complete=True,train_flybys=sorted(RGB_ALLOWED-VALIDATION),
        validation_flybys=sorted(VALIDATION),train_images=len(a),validation_images=len(b),train_vortices=sum(len(r["objects"]) for r in a),
        validation_vortices=sum(len(r["objects"]) for r in b),plateau_patience=patience,max_epochs=epochs))
    return file


def transfer(checkpoint):
    from run_experiment2_stage3 import predict_tta
    path,rgb=rgb_rows("rgb_geometry")
    train_rows,_=split(rgb)
    sample=sorted(train_rows,key=lambda r:r["id"])[::31]
    calibration=RGBWindows(path,sample,False)
    calibration_loader=loaders(calibration,False)
    paired=s1.scene_records(s1.FIXED)
    by_id={r["id"]:r for r in paired}
    arrays=s1.read_arrays(paired)
    angles=json.loads((s1.OUT/"angles.json").read_text())
    output={}
    for tag in ("imagenet_initialization","jupiter_pretrained"):
        torch.manual_seed(0)
        model=s2.DenseDetector("convnext_tiny",0,True).cuda()
        if tag=="jupiter_pretrained":
            model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"),strict=True)
        pred=predict_tta(model,calibration_loader)
        ranked=Ranked(calibration.scaled,pred,.1,"ellipse")
        cut=max(s2.CUTS,key=lambda c:(ranked.metrics(cut=c)["f1"],c))
        all_rows=[]; all_predictions=[]
        for fold in sorted((s1.DATA/"paired_flyby_folds").glob("fold_*")):
            rows=s1.scene_records(fold)
            train=[r for r in rows if r["split"]=="train"]
            test=[r for r in rows if r["split"]=="test"]
            stats=s1.fit(train,arrays,angles)
            prepared={r["id"]:(*s1.preprocess(by_id[r["id"]],arrays,angles,stats,s2.SIZE),s2.targets(r)) for r in test}
            test_loader=loaders(s2.Windows(test,prepared,"A",False,0),False)
            all_predictions.extend(predict_tta(model,test_loader))
            all_rows.extend(test)
        assert len({r["id"] for r in all_rows})==81
        output[tag]=dict(threshold=cut,box=Ranked(all_rows,all_predictions,cut,"box").metrics(),
            ellipse=Ranked(all_rows,all_predictions,cut,"ellipse").metrics(),
            predictions=all_predictions,test_ids=[r["id"] for r in all_rows])
        del model
    s1.write_json(OUT/"pretrain_rgb_15flyby/zero_shot_transfer.json",output)
    print("Zero-shot transfer",[(k,v["box"]["ap50"],v["ellipse"]["ap50"],v["ellipse"]["f1"]) for k,v in output.items()],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=18)
    parser.add_argument("--patience",type=int,default=4)
    parser.add_argument("--train-only",action="store_true")
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    checkpoint=train(args.epochs,args.patience)
    if not args.train_only:
        transfer(checkpoint)


if __name__=="__main__":
    main()


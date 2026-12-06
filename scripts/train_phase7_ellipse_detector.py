"""Train an oriented ellipse detector and evaluate held-out shape errors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from numpy.typing import ArrayLike
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from phase7_geometry import SOURCES
from train_phase7_detector import (
    STRIDE, Scenes, VortexDetector, criterion, iou, scene_records,
)

local_deps = SOURCES / "python_deps"
if local_deps.is_dir():
    sys.path.insert(0,str(local_deps))
import cv2

ANGLES=np.linspace(0,2*np.pi,32,endpoint=False)
CIRCLE=np.column_stack((np.cos(ANGLES),np.sin(ANGLES)))


class EllipseDetector(VortexDetector):
    def __init__(self):
        super().__init__()
        self.oriented=nn.Conv2d(self.head[0].out_channels,4,1)

    def forward(self, bands):
        features=self.features(bands)
        raw_box=self.distances(features)
        boxes=torch.cat((raw_box[:,:2].sigmoid(), F.softplus(raw_box[:,2:])),dim=1)
        shape=self.oriented(features)
        return self.centres(features)[:,0], boxes, shape

    @staticmethod
    def shape_values(shape):
        minor=F.softplus(shape[:,1:2])
        major=minor+F.softplus(shape[:,0:1])
        return torch.cat((major,minor,F.normalize(shape[:,2:],dim=1,eps=1e-5)),dim=1)


def distribution_loss(prediction, target, positive):
    predicted=prediction.permute(0,2,3,1)[positive]
    actual=target.permute(0,2,3,1)[positive]
    if not len(actual):
        return prediction.sum()*0
    size_loss=F.smooth_l1_loss(predicted[:,:2],actual[:,:2])
    major,minor=torch.expm1(actual[:,:2]).unbind(dim=1)
    angle_weight=(1-minor/major.clamp_min(.01)).clamp(0,1)
    alignment=(predicted[:,2:]*actual[:,2:]).sum(dim=1)
    return 3*size_loss+(angle_weight*(1-alignment)).mean()


def polygons(geometry):
    cx,cy,a,b,h=geometry
    ct,st=np.cos(h),np.sin(h)
    return np.ascontiguousarray((CIRCLE*[a,b])@np.array([[ct,st],[-st,ct]])+[cx,cy],dtype=np.float32)


def overlap(a,b):
    if (a.max(axis=0)<b.min(axis=0)).any() or (b.max(axis=0)<a.min(axis=0)).any():
        return 0.
    common=cv2.intersectConvexConvex(a,b)[0]
    return float(np.clip(common/max(cv2.contourArea(a)+cv2.contourArea(b)-common,1e-8),0,1))


def evaluate(model,loader,device):
    model.eval()
    output=[]
    with torch.inference_mode():
        for inputs,_,_,_,mask,_,_ in loader:
            logits,box,shape=model(inputs.to(device))
            probability=logits.sigmoid()
            peaks=probability==F.max_pool2d(probability[:,None],3,1,1)[:,0]
            vals=(probability*peaks).cpu().numpy()
            offsets=box.cpu().numpy()
            ellipse=model.shape_values(shape).cpu().numpy()
            for heat,offsets_here,ellipse_here,scored in zip(vals,offsets,ellipse,mask.numpy()):
                found=[]
                h,w=heat.shape
                for flat in np.argsort(heat.ravel())[::-1][:60]:
                    y,x=divmod(int(flat),w)
                    score=float(heat[y,x])
                    if score<.015:
                        break
                    dx,dy,_,_=offsets_here[:,y,x]
                    cx,cy=STRIDE*(x+dx),STRIDE*(y+dy)
                    if not scored[min(int(cy),scored.shape[0]-1),min(int(cx),scored.shape[1]-1)]:
                        continue
                    a,b,s,c=ellipse_here[:,y,x]
                    a,b=STRIDE*np.expm1(np.minimum([a,b],7))
                    geometry=np.array([cx,cy,a,b,np.arctan2(s,c)/2])
                    if min(a,b)<1:
                        continue
                    poly=polygons(geometry)
                    if not any(overlap(poly,last[2])>.50 for last in found):
                        found.append((score,geometry,poly))
                output.append(found)
    return output


def metrics(records,predictions,side,threshold=.2,measure=True, min_iou=.5):
    references=[]
    for r in records:
        scale=side/r.get("width",side) if side else 1.
        entries=[]
        for obj in r["objects"]:
            item=obj["ellipse"]
            cx,cy=item["center_xy"]
            a,b=item["semiaxes"]
            geometry=np.array([cx*scale,cy*scale,a*scale,b*scale,np.deg2rad(item["clockwise_degrees"])])
            entries.append((geometry,polygons(geometry),scale))
        references.append(entries)
    count=sum(map(len,references))
    used=[np.zeros(len(r),bool) for r in references]
    ranked=sorted(((-score,i,j,g,p) for i,group in enumerate(predictions) for j,(score,g,p) in enumerate(group)),
                  key=lambda p:p[:3])
    matched=[]
    hits=np.zeros(len(ranked))
    boundary=sum(-r[0]>=threshold for r in ranked)
    for k,(_,i,_,geometry,poly) in enumerate(ranked):
        choices=[0 if used[i][j] else overlap(poly,obj[1]) for j,obj in enumerate(references[i])]
        if choices and max(choices)>=min_iou:
            j=int(np.argmax(choices))
            used[i][j]=True
            hits[k]=1
            if measure:
                truth,_,scale=references[i][j]
                err=dict(centre_original_px=np.linalg.norm(geometry[:2]-truth[:2])/scale,
                         major_axis_original_px=abs(geometry[2]-truth[2])/scale,
                         minor_axis_original_px=abs(geometry[3]-truth[3])/scale,
                         aspect_ratio_error=abs(geometry[2]/geometry[3]-truth[2]/truth[3]),iou=choices[j])
                if truth[2]/truth[3]>=1.15:
                    angle=(geometry[4]-truth[4]+np.pi/2)%np.pi-np.pi/2
                    err["orientation_error_deg"]=abs(np.rad2deg(angle))
                matched.append(err)
    precision=hits.cumsum()/np.arange(1,len(hits)+1)
    recall=hits.cumsum()/max(count,1)
    ap=float(np.mean([precision[recall>=q].max(initial=0.) for q in np.linspace(0,1,101)]))
    tp=int(hits[:boundary].sum())
    errors={key:round(float(np.median([r[key] for r in matched if key in r])),5)
            for key in matched[0].keys() | {"orientation_error_deg"}
            if any(key in r for r in matched)} if matched else {}
    return dict(scenes=len(records),instances=count,true_positives=tp,false_positives=boundary-tp,
                recall=tp/max(count,1),ellipse_ap=ap,matched_shape_medians=errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--rgb-size",type=int)
    parser.add_argument("--paired-stretch",action="store_true")
    parser.add_argument("--methane-fill",action="store_true",
                        help="include estimated methane where separately measured methane is unavailable")
    parser.add_argument("--mode",choices=("rgb","rgb-methane"),default="rgb")
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--batch-size",type=int,default=12)
    parser.add_argument("--init-checkpoint",type=Path)
    args=parser.parse_args()
    if args.methane_fill and args.mode != "rgb-methane":
        parser.error("--methane-fill requires --mode rgb-methane")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(20261205)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records=scene_records(args.dataset)
    groups={key:[r for r in records if r["split"]==key] for key in ("train","validation","test")}
    if not all(any(r["objects"] for r in group) for group in groups.values()):
        raise ValueError("An ellipse-evaluation split needs positives")
    if args.rgb_size is not None and (args.rgb_size%STRIDE or args.rgb_size<=0 or any("tensor" in r for r in records)):
        raise ValueError("Resizing applies only to original square RGB scenes")
    if args.mode=="rgb-methane" and any("tensor" not in r for r in records):
        raise ValueError("Measured methane tensors are required")
    sets={key:Scenes(args.dataset,group,args.mode=="rgb-methane",key=="train",args.rgb_size,geometry=True,paired_stretch=args.paired_stretch,methane_fill=args.methane_fill)
          for key,group in groups.items()}
    loaders={key:DataLoader(value,batch_size=args.batch_size,shuffle=(key=="train")) for key,value in sets.items()}
    model=EllipseDetector().to(device)
    if args.init_checkpoint:
        differences=model.load_state_dict(torch.load(args.init_checkpoint,map_location=device,weights_only=True),strict=False)
        if differences.unexpected_keys or set(differences.missing_keys)-{"oriented.weight","oriented.bias"}:
            raise ValueError(f"Incompatible detector checkpoint {differences}")
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    best=-1.
    history=[]
    for epoch in range(args.epochs):
        model.train()
        losses=[]
        for inputs,heat,box,mask,_,_,labels in loaders["train"]:
            logits,boxes,shape=model(inputs.to(device))
            heat=heat.to(device)
            loss=criterion(logits,boxes,heat,box.to(device),mask.to(device))
            loss+=distribution_loss(model.shape_values(shape),labels.to(device),heat.eq(1))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite ellipse training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        decoded=evaluate(model,loaders["validation"],device)
        val=metrics(groups["validation"],decoded,args.rgb_size,measure=False)
        report=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=val)
        history.append(report)
        print(report,flush=True)
        if val["ellipse_ap"]>best:
            best=val["ellipse_ap"]
            torch.save(model.state_dict(),args.output/"best.pt")
    model.load_state_dict(torch.load(args.output/"best.pt",map_location=device,weights_only=True))
    predicted=evaluate(model,loaders["test"],device)
    results=dict(mode=args.mode,methane_fill=args.methane_fill,history=history,test_ap50=metrics(groups["test"],predicted,args.rgb_size),
                 test_ap75=metrics(groups["test"],predicted,args.rgb_size,min_iou=.75),
                 test_by_flyby={orbit:metrics([r for r in groups["test"] if r["orbit"]==orbit],
                    [p for r,p in zip(groups["test"],predicted) if r["orbit"]==orbit],args.rgb_size)
                    for orbit in sorted({r["orbit"] for r in groups["test"]})})
    (args.output/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(results["test_ap50"],results["test_ap75"],flush=True)


if __name__=="__main__":
    main()

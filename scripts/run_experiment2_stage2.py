"""Train the two pretrained dense vortex detectors for Experiment 2 Stage 2."""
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
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    ConvNeXt_Tiny_Weights, ResNet34_Weights, convnext_tiny, resnet34,
)

import run_experiment2_stage1 as stage1
from run_experiment2_warmup import ExpandedStem, configure, warmup_cosine
from score_experiment2_stage2 import Ranked

OUT = Path("outputs/experiment_2_stage2")
ARCHITECTURES = ("resnet34", "convnext_tiny")
CHANNELS = {"A": [0, 1, 2], "B": [0, 1, 2, 3, 6], "C": [0, 1, 2, 4, 5, 6]}
CUTS = (.02, .04, .06, .08, .1, .15, .2, .3, .4, .5, .6, .7, .8)
SIZE = 256


class DenseDetector(nn.Module):
    def __init__(self, arch, extra, pretrained):
        super().__init__()
        self.arch = arch
        if arch == "resnet34":
            e = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            del e.fc, e.avgpool
            widths = (64, 128, 256, 512)
            if extra:
                with torch.random.fork_rng(devices=[]):
                    e.conv1 = ExpandedStem(e.conv1, extra)
        else:
            e = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            del e.classifier, e.avgpool
            widths = (96, 192, 384, 768)
            if extra:
                with torch.random.fork_rng(devices=[]):
                    e.features[0][0] = ExpandedStem(e.features[0][0], extra)
        self.encoder = e
        self.lateral = nn.ModuleList(nn.Conv2d(width, 64, 1) for width in widths)
        self.smooth = nn.ModuleList(nn.Sequential(nn.Conv2d(64, 64, 3, padding=1),
                                     nn.GroupNorm(8, 64), nn.SiLU()) for _ in widths[:-1])
        self.head = nn.Conv2d(64, 2, 1)
        with torch.no_grad():
            self.head.bias.fill_(-2.2)
        self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

    @property
    def stem(self):
        return self.encoder.conv1 if self.arch == "resnet34" else self.encoder.features[0][0]

    def forward(self, bands):
        rgb = (bands[:, :3] - self.mean) / self.std
        bands = torch.cat((rgb, bands[:, 3:]), 1) if bands.shape[1] > 3 else rgb.contiguous()
        e = self.encoder
        levels = []
        if self.arch == "resnet34":
            x = e.maxpool(e.relu(e.bn1(e.conv1(bands))))
            for layer in (e.layer1, e.layer2, e.layer3, e.layer4):
                x = layer(x)
                levels.append(x)
        else:
            x = bands
            for index, layer in enumerate(e.features):
                x = layer(x)
                if index % 2:
                    levels.append(x)
        top = self.lateral[-1](levels[-1])
        for i in range(2, -1, -1):
            top = self.smooth[i](self.lateral[i](levels[i]) + F.interpolate(top, levels[i].shape[-2:], mode="nearest"))
        return F.interpolate(self.head(top).float(), (SIZE, SIZE), mode="bilinear", align_corners=False)


def targets(record):
    mask = np.zeros((SIZE,SIZE), np.uint8)
    center = np.zeros((SIZE,SIZE), np.float32)
    yy, xx = np.ogrid[:SIZE,:SIZE]
    for obj in record["objects"]:
        ellipse = obj["ellipse"]
        coords = np.rint(np.asarray(obj["polygon"]) * (SIZE/128)).astype(np.int32)
        cv2.fillPoly(mask, [coords], 1)
        x,y = np.rint(np.asarray(ellipse["center_xy"])*(SIZE/128)).astype(int)
        sigma = max(2, min(ellipse["semiaxes"])*(SIZE/128)*.20)
        center = np.maximum(center, np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2)))
    return np.stack((mask,center)).astype(np.float32)


class Windows(Dataset):
    def __init__(self, rows, prepared, variant, train, seed):
        self.items = [(bands[CHANNELS[variant]], bands[6].astype(bool), score, target)
                      for bands, score, target in (prepared[row["id"]] for row in rows)]
        self.train = train
        self.random = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        bands, valid, score, target = self.items[index]
        bands = bands.copy()
        if self.train:
            gain = self.random.uniform(.93,1.07)
            bias = self.random.uniform(-.035,.035)
            bands[:3] = np.clip(bands[:3]*gain+bias,0,1)
            bands[:3,~valid] = 0
            if self.random.random()<.5:
                bands,score,target=bands[:,:,::-1],score[:,::-1],target[:,:,::-1]
            if self.random.random()<.5:
                bands,score,target=bands[:,::-1,:],score[::-1,:],target[:,::-1,:]
        return bands.copy(), target.copy(), score.copy()


def loss_fn(logits, target, score):
    mask, center = logits.unbind(1)
    target_mask, target_center = target.unbind(1)
    bce = F.binary_cross_entropy_with_logits(mask[score], target_mask[score])
    prob = mask.sigmoid()*score
    truth = target_mask*score
    dice = 1 - ((2*(prob*truth).sum((1,2))+1)/(prob.sum((1,2))+truth.sum((1,2))+1)).mean()
    cp = center.sigmoid()
    positive = score & (target_center == 1)
    negatives = score & ~positive
    focal = (-(F.logsigmoid(center)*(1-cp).square())[positive].sum()
             -(F.logsigmoid(-center)*cp.square()*(1-target_center).pow(4))[negatives].sum())
    return bce + dice + focal / positive.sum().clamp(min=1)


def decode(mask, center, score):
    foreground = (mask >= .5) & score
    peaks = (center == cv2.dilate(center, np.ones((9,9), np.uint8))) & foreground & (center >= .02)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    detections = []
    for component in np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=24)+1:
        y,x = np.nonzero(labels==component)
        coords = np.column_stack((x,y))
        peak_coords = coords[peaks[y,x]]
        if len(peak_coords):
            peak_scores = center[peak_coords[:,1],peak_coords[:,0]]
            peak_coords = peak_coords[np.argsort(-peak_scores,kind="stable")[:8]]
        else:
            peak_coords = coords[[center[y,x].argmax()]]
        assignment = np.square(coords[:,None,:]-peak_coords[None,:,:]).sum(axis=2).argmin(axis=1)
        for k, (px,py) in enumerate(peak_coords):
            points = coords[assignment==k]
            if len(points)<24:
                continue
            hull = cv2.convexHull(points.astype(np.float32))
            if len(hull)<5:
                continue
            (cx,cy),(w,h),angle = cv2.fitEllipse(hull)
            if h>w:
                w,h = h,w
                angle += 90
            ellipse = np.asarray([cx,cy,w,h,angle],dtype=float)
            if not np.isfinite(ellipse).all() or min(w,h)<2 or max(w,h)>SIZE*2:
                continue
            ix,iy=int(np.clip(round(cx),0,SIZE-1)),int(np.clip(round(cy),0,SIZE-1))
            if not score[iy,ix]:
                continue
            ys,xs=points[:,1],points[:,0]
            confidence=float(np.sqrt(float(center[py,px])*float(mask[ys,xs].mean())))
            if confidence < .005:
                continue
            scale=128/SIZE
            detections.append(dict(score=confidence,box=(np.r_[points.min(0),points.max(0)+1]*scale).tolist(),
                                   ellipse=[cx*scale,cy*scale,w*scale/2,h*scale/2,angle%180]))
    return sorted(detections,key=lambda p:-p["score"])[:40]


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    out=[]
    for bands,_,mask in loader:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw=model(bands.cuda())
        probabilities=raw.sigmoid().cpu().numpy()
        out.extend(decode(p[0],p[1],s) for p,s in zip(probabilities,mask.numpy(),strict=True))
    return out


def scorer(rows, predictions, cut):
    tracks = {kind: Ranked(rows, predictions, cut, kind) for kind in ("box","ellipse")}
    return {kind: rank.metrics() for kind,rank in tracks.items()}


def atomic_checkpoint(model, path):
    temporary=path.with_suffix(".tmp")
    torch.save(model.state_dict(),temporary)
    temporary.replace(path)


def run(arch, fold, variant, seed, rows, prepared, epochs, out):
    out.mkdir(parents=True,exist_ok=True)
    file=out/"result.json"
    if file.exists():
        return
    loaders = {p: DataLoader(Windows(group,prepared,variant,p=="train",seed),batch_size=8,shuffle=p=="train",
                             generator=torch.Generator().manual_seed(seed)) for p,group in rows.items()}
    torch.manual_seed(seed)
    extra=len(CHANNELS[variant])-3
    model=DenseDetector(arch,extra,True).cuda().eval()
    if extra:
        torch.manual_seed(seed)
        baseline=DenseDetector(arch,0,True).cuda().eval()
        sample=next(iter(loaders["validation"]))[0].cuda()
        with torch.no_grad():
            expected=baseline(sample[:,:3].contiguous())
            actual=model(sample)
            assert torch.equal(actual,expected), (arch,variant,float((actual-expected).abs().max()))
        assert torch.count_nonzero(model.stem.weight[:,3:])==0
        del baseline
    torch.manual_seed(seed)
    decoder=[p for name,p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=1e-4),dict(params=decoder,lr=5e-4)])
    schedule=warmup_cosine(optimizer,max(epochs,6))
    best=-1
    best_path=out/"best.pt"
    log=[]
    norms=[]
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        for step,(bands,target,score) in enumerate(loaders["train"]):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(bands.cuda())
                loss=loss_fn(logits,target.cuda(),score.cuda())
            assert torch.isfinite(loss)
            loss.backward()
            if extra and epoch==1 and step==0:
                norms=model.stem.weight.grad[:,3:].float().square().sum((0,2,3)).sqrt().tolist()
                assert min(norms)>0 and np.isfinite(norms).all(), (arch,variant,norms)
                print("gradient",arch,fold,variant,seed,norms,flush=True)
            optimizer.step()
            losses.append(loss.detach())
        schedule.step()
        vp=predict(model,loaders["validation"])
        estimate=Ranked(rows["validation"],vp,.1,"ellipse").metrics()["ap50"]
        log.append(dict(epoch=epoch,loss=float(torch.stack(losses).mean()),val_ellipse_ap50=estimate))
        if estimate>best:
            best=estimate
            best_epoch=epoch
            atomic_checkpoint(model,best_path)
        if epoch%20==0 or epoch==epochs:
            print(arch,fold,variant,seed,"epoch",epoch,"val AP50",round(estimate,4),
                  "elapsed",round(time.monotonic()-start,1),flush=True)
    state=torch.load(best_path,weights_only=True,map_location="cpu")
    model.load_state_dict(state,strict=True)
    vp=predict(model,loaders["validation"])
    ranked=Ranked(rows["validation"],vp,.1,"ellipse")
    cut=max(CUTS,key=lambda c:(ranked.metrics(cut=c)["f1"],c))
    tp=predict(model,loaders["test"])
    test=scorer(rows["test"],tp,cut)
    del model
    replay=DenseDetector(arch,extra,False).cuda()
    replay.load_state_dict(state,strict=True)
    assert predict(replay,loaders["test"])==tp, (arch,fold,variant,seed)
    with best_path.open("rb") as checkpoint:
        digest=hashlib.file_digest(checkpoint,"sha256").hexdigest()
    stage1.write_json(file,dict(architecture=arch,fold=fold,variant=variant,seed=seed,epochs=epochs,best_epoch=best_epoch,
        validation_ellipse_ap50=best,threshold=cut,
        test=test,test_ids=[r["id"] for r in rows["test"]],predictions=tp,history=log,
        replay_exact=True,gradient_norms=norms,step_zero_exact=True,
        best_sha256=digest,
        seconds=round(time.monotonic()-start,2)))
    print("complete",arch,fold,variant,seed,test,"seconds",round(time.monotonic()-start,1),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=ARCHITECTURES)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    configure()
    cv2.setNumThreads(1)
    root=OUT/"smoke" if args.smoke else OUT
    fixed=stage1.scene_records(stage1.FIXED)
    arrays=stage1.read_arrays(fixed)
    geometry=json.loads((stage1.OUT/"angles.json").read_text())
    for arch in ([args.arch] if args.arch else ARCHITECTURES):
        for path in sorted((stage1.DATA/"paired_flyby_folds").glob("fold_*")):
            rows={p:[r for r in stage1.scene_records(path) if r["split"]==p] for p in stage1.PARTS}
            flybys=[{r["orbit"] for r in rows[p]} for p in stage1.PARTS]
            assert all(not a&b for i,a in enumerate(flybys) for b in flybys[i+1:])
            assert len({r["id"] for part in rows.values() for r in part})==81
            stats=stage1.fit(rows["train"],arrays,geometry)
            root.mkdir(parents=True,exist_ok=True)
            stage1.write_json(root/f"{path.name}_preprocessing.json",stats)
            prepared={r["id"]:(*stage1.preprocess(r,arrays,geometry,stats,SIZE),targets(r)) for r in fixed}
            if args.smoke:
                rows["test"]=rows["validation"]
            for seed in ([0] if args.smoke else range(3)):
                for variant in (["B","C"] if args.smoke else CHANNELS):
                    run(arch,path.name,variant,seed,rows,prepared,2 if args.smoke else 80,
                        root/arch/path.name/variant/f"seed_{seed}")
            if args.smoke:
                break


if __name__=="__main__":
    main()


"""Stage 4 native, fine-tuned Foundation & Pretrained-Pair benchmark."""
import argparse
import ast
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time
import types

import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

import run_experiment2_stage3b as b
from pretrain_experiment2_stage3_methane import MethaneEncoder
from score_experiment2_stage2 import Ranked

OUT=Path("outputs/experiment_2_stage4_foundation")
TOOLS=Path(r"D:\Work\Development\Tools\JOVIS-Stage4")
ARCH=("dofa","dino","dformerv2_small")
WAVELENGTHS=(.70,.55,.48,.889)
ARMS={"dofa":("RGB","raw","detrended"),"dino":("RGB","gated"),"dformerv2_small":("RGB","depth")}
FREEZE={"dofa":10,"dino":8,"dformerv2_small":0}


def provenance():
    entries=json.loads((TOOLS/"provenance.json").read_text())
    for item in entries:
        with (TOOLS/item["name"]).open("rb") as file:
            assert hashlib.file_digest(file,"sha256").hexdigest()==item["sha256"]
    probe=json.loads((OUT/"dependency_probe.json").read_text())
    if probe["dino"]=="dinov3_convnext_tiny":
        file=TOOLS/"dinov3_convnext_tiny.pt"
        source=Path(r"D:\Work\Development\Tools\JOVIS-HF/hub/models--timm--convnext_tiny.dinov3_lvd1689m/refs/main")
        with file.open("rb") as f:
            entries.append(dict(name=file.name,sha256=hashlib.file_digest(f,"sha256").hexdigest(),bytes=file.stat().st_size,
              url="https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m",revision=source.read_text().strip() if source.exists() else None))
    entries.append(dict(name="DFormer repository",url="https://github.com/VCIP-RGBD/DFormer",
                        cloned_commit=(Path("third_party/DFormer/.git/refs/heads/main").read_text().strip()
                            if Path("third_party/DFormer/.git/refs/heads/main").exists() else None)))
    return entries


def dofa_module():
    path=TOOLS/"packages/torchgeo/models/dofa.py"
    if not path.exists():
        path=TOOLS/"upstream_dofa.py"
    # Load the installed TorchGeo model module directly. Importing the whole
    # model registry would also load unrelated geospatial/segmentation extras.
    spec=importlib.util.spec_from_file_location("jovis_torchgeo_dofa",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dformer_module():
    path=Path("third_party/DFormer/models/encoders/DFormerv2.py")
    if not path.exists():
        path=TOOLS/"upstream_dformer.py"
    tree=ast.parse(path.read_text(encoding="utf-8"))
    # MMEngine's optional pretrained checkpoint handlers are not called. The
    # backbone executes the official pure-PyTorch geometry attention.
    tree.body=[node for node in tree.body if not isinstance(node,ast.ImportFrom)
               or node.module!="mmengine.runner.checkpoint"]
    mod=types.ModuleType("jovis_dformerv2")
    exec(compile(tree,str(path),"exec"),mod.__dict__)
    return mod


class Backbones:
    def __init__(self):
        self.probe=json.loads((OUT/"dependency_probe.json").read_text())
        self.dofa=None
        self.dformer=None
        self.weights={}
        self.dino_name=self.probe["dino"]

    def init(self,key):
        if key=="dofa":
            self.dofa=dofa_module()
            url=self.dofa.DOFABase16_Weights.DOFA_MAE.url
            assert "a0275954" in url
        elif key=="dformerv2_small":
            begin=time.monotonic()
            self.dformer=dformer_module()
            assert time.monotonic()-begin<600

    def encoder(self,key):
        if key=="dofa":
            return self.dofa.dofa_base_patch16_224(num_classes=0),(768,)*4
        if key=="dino":
            if self.dino_name=="dinov3_convnext_tiny":
                m=timm.create_model("convnext_tiny.dinov3_lvd1689m",pretrained=False,features_only=True)
                return m,tuple(m.feature_info.channels()[:3])
            m=timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m",img_size=224,num_classes=0)
            return m,(384,)*3
        return self.dformer.DFormerv2_S(),(64,128,256,512)

    def state(self,key,m):
        if key not in self.weights:
            if key=="dofa":
                state=torch.load(TOOLS/"dofa_base.pth",map_location="cpu",weights_only=True)
            elif key=="dino":
                if self.dino_name=="dinov3_convnext_tiny":
                    state=torch.load(TOOLS/"dinov3_convnext_tiny.pt",map_location="cpu",weights_only=True)
                else:
                    raw=load_file(str(TOOLS/"dinov2_reg.safetensors"))
                    state=timm.models.vision_transformer.checkpoint_filter_fn(raw,m)
            else:
                state=torch.load(TOOLS/"dformerv2_small.pth",map_location="cpu",weights_only=True)["state_dict"]
            self.weights[key]=state
        state=self.weights[key]
        status=m.load_state_dict(state,strict=key=="dino")
        if key=="dofa":
            assert set(status.missing_keys)=={"fc_norm.weight","fc_norm.bias"} and not status.unexpected_keys,status
        if key=="dformerv2_small":
            assert set(status.missing_keys)=={f"extra_norms.{i}.{w}" for i in range(3) for w in ("weight","bias")},status
            assert all(k.startswith(("proj.","norm.","head.","aux_head.")) for k in status.unexpected_keys),status


class Model(nn.Module):
    def __init__(self,registry,key,arm,ssl=None,replay=False):
        super().__init__()
        self.arch=key
        self.arm=arm
        self.registry=registry
        self.encoder,dims=registry.encoder(key)
        if not replay:
            registry.state(key,self.encoder)
        # Native RGB and methane arms receive the same support-mask lateral
        # input. The pretrained DINO RGB arm keeps the Stage 3B RGB contract.
        self.lateral=nn.ModuleList(nn.Conv2d(d+(key!="dino"),64,1) for d in dims)
        self.smooth=nn.ModuleList(nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU()) for _ in dims)
        self.head=nn.Conv2d(64,2,1)
        nn.init.constant_(self.head.bias,-2.2)
        self.register_buffer("mean",torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std",torch.tensor([.229,.224,.225]).view(1,3,1,1))
        if key=="dofa" and arm=="detrended":
            self.residual=nn.ModuleList(nn.Conv2d(1,64,1,bias=False) for _ in dims)
            for mod in self.residual:
                nn.init.zeros_(mod.weight)
        if arm=="gated":
            self.methane=MethaneEncoder()
            if ssl is not None:
                self.methane.load_state_dict(ssl,strict=True)
            self.projections=nn.ModuleList(nn.Conv2d(c,64,1) for c in (32,64,96))
            self.gates=nn.ModuleList(nn.Conv2d(c+65,64,1) for c in (32,64,96))
            for p,g in zip(self.projections,self.gates,strict=True):
                nn.init.zeros_(p.weight)
                nn.init.zeros_(p.bias)
                nn.init.constant_(g.bias,-2.)

    # Avoid recursively copying cached source state dicts in EMA deepcopy.
    def __deepcopy__(self,memo):
        registry=self.registry
        self.registry=None
        try:
            from copy import deepcopy
            result=type(self).__new__(type(self))
            memo[id(self)]=result
            result.__dict__.update(deepcopy(self.__dict__,memo))
            result.registry=registry
            return result
        finally:
            self.registry=registry

    def wave_features(self,x,waves):
        m=self.encoder
        with torch.autocast("cuda",enabled=False):
            tokens,_=m.patch_embed(x.float(),torch.tensor(waves,device=x.device,dtype=torch.float32))
        tokens=tokens+m.pos_embed[:,1:,:]
        tokens=torch.cat(((m.cls_token+m.pos_embed[:,:1]).expand(len(x),-1,-1),tokens),1)
        size=14
        levels=[]
        for i,block in enumerate(m.blocks):
            tokens=block(tokens)
            if i in (3,5,7,11):
                z=F.layer_norm(tokens[:,1:].float(),(768,))
                levels.append(z.transpose(1,2).reshape(len(x),768,size,size))
        return levels

    def forward(self,bands,drop=False):
        rgb=((bands[:,:3]-self.mean)/self.std).contiguous()
        valid=bands[:,6:7] if bands.shape[1]>6 else torch.zeros_like(rgb[:,:1])
        if self.arch=="dofa":
            if self.arm=="RGB":
                features=self.wave_features(rgb,WAVELENGTHS[:3])
            else:
                ch=bands[:,3:4] if self.arm=="raw" else bands[:,4:5]
                ch=ch*valid if not drop else torch.zeros_like(ch)
                features=self.wave_features(torch.cat((rgb,ch),1),WAVELENGTHS)
        elif self.arch=="dino":
            if self.registry.dino_name=="dinov3_convnext_tiny":
                features=self.encoder(rgb)[:3]
            else:
                features=self.encoder.forward_intermediates(rgb,indices=[3,7,11],norm=True,intermediates_only=True)
        else:
            local=bands[:,4:5]*valid if self.arm=="depth" and not drop else torch.zeros_like(rgb[:,:1])
            features=self.encoder(rgb,local)
        scales=(b.s2.SIZE//4,b.s2.SIZE//8,b.s2.SIZE//16,b.s2.SIZE//32)
        levels=[]
        for i,(lateral,x) in enumerate(zip(self.lateral,features,strict=True)):
            if self.arch!="dino":
                support=F.adaptive_avg_pool2d(valid,x.shape[-2:])
                x=torch.cat((x,support.to(x.dtype)),1)
            levels.append(F.interpolate(lateral(x),size=(scales[i],)*2,mode="nearest"))
        if self.arch=="dofa" and self.arm=="detrended" and not drop:
            r=bands[:,5:6]*valid
            for i,proj in enumerate(self.residual):
                v=F.adaptive_avg_pool2d(valid,levels[i].shape[-2:])
                levels[i]=levels[i]+proj(F.adaptive_avg_pool2d(r,levels[i].shape[-2:]))*v.to(levels[i].dtype)
        if self.arm=="gated" and not drop:
            for i,(m,v) in enumerate(self.methane(bands[:,[4,5,6]].contiguous())):
                m=F.interpolate(m,levels[i].shape[-2:],mode="nearest").to(levels[i].dtype)
                v=F.interpolate(v,levels[i].shape[-2:],mode="nearest").to(levels[i].dtype)
                gate=self.gates[i](torch.cat((levels[i],m,v),1)).sigmoid()
                levels[i]=levels[i]+(gate*v)*self.projections[i](m)
        k=len(levels)-1
        top=self.smooth[k](levels[k])
        for i in range(k-1,-1,-1):
            top=self.smooth[i](levels[i]+F.interpolate(top,levels[i].shape[-2:],mode="nearest"))
        return F.interpolate(self.head(top).float(),(b.s2.SIZE,b.s2.SIZE),mode="bilinear",align_corners=False)


def set_schedule(model,opt,epoch,epochs):
    arch=model.arch
    freeze=FREEZE[arch]
    if arch=="dofa":
        model.encoder.requires_grad_(False)
        if epoch>freeze:
            model.encoder.blocks[6:].requires_grad_(True)
            model.encoder.patch_embed.requires_grad_(True)
        else:
            model.encoder.eval()
    elif arch=="dino":
        model.encoder.requires_grad_(epoch>freeze)
        if epoch<=freeze:
            model.encoder.eval()
    if epoch<=5:
        decay=epoch/5
    elif freeze and epoch<=freeze:
        decay=1.
    else:
        start=max(6,freeze+1)
        decay=.5*(1+math.cos(math.pi*(epoch-start)/(epochs-start+1)))
    opt.param_groups[0]["lr"]=(5e-5 if arch=="dformerv2_small" else 2e-5)*decay if epoch>freeze else 0
    opt.param_groups[1]["lr"]=(5e-4 if freeze and epoch<=freeze else 3e-4)*decay
    return [g["lr"] for g in opt.param_groups]


@torch.inference_mode()
def native_audit(model,rows,loader):
    model.eval()
    if model.arm=="gated":
        return b.fusion_audit(model,rows,loader)
    group=defaultdict(list)
    offset=0
    for bands,_,_ in loader:
        x=bands.cuda(non_blocking=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            delta=(model(x)-model(x,True)).abs().flatten(1).mean(1).tolist()
        for row,d in zip(rows[offset:offset+len(x)],delta,strict=True):
            group[row["orbit"]].append(d)
        offset+=len(x)
    audit=dict(flyby={str(k):dict(windows=len(v),mean_logit_mae=float(np.mean(v)),
                               windows_changed=sum(d>0 for d in v)) for k,v in sorted(group.items())})
    if model.arch=="dofa":
        embed=model.encoder.patch_embed
        pos=model.registry.dofa.position_embedding(embed.dynamic_embed_dim,torch.tensor(WAVELENGTHS,device="cuda")*1000)
        weights,_=embed.weight_generator(embed.fclayer(pos))
        audit["methane_patch_kernel_l2"]=float((weights[-1]*embed.scaler).norm())
        if model.arm=="detrended":
            audit["residual_projection_l2"]=[float(p.weight.norm()) for p in model.residual]
    elif model.arch=="dformerv2_small":
        geometry=[float(p.flatten()[1].abs()) for n,p in model.encoder.named_parameters()
                  if n.endswith("Geo.weight") and p.numel()==2]
        if not geometry:
            geometry=[float(m.weight.flatten()[1].abs()) for m in model.encoder.modules()
                      if m.__class__.__name__=="GeoPriorGen"]
        assert geometry
        audit["depth_attention_l2"]=float(np.linalg.norm(geometry))
    return audit


def fit(registry,key,fold,arm,seed,groups,prepared,ssl,out,epochs):
    out.mkdir(exist_ok=True,parents=True)
    file=out/"result.json"
    if file.exists():
        return
    b.s2.CHANNELS["stage4_all"]=list(range(7))
    loads={p:b.old.loaders(b.s2.Windows(rows,prepared,"stage4_all",p=="train",seed),p=="train",seed) for p,rows in groups.items()}
    clean=b.old.loaders(b.s2.Windows(groups["train"],prepared,"stage4_all",False,seed),False)
    torch.manual_seed(seed)
    model=Model(registry,key,arm,ssl).cuda().eval()
    proof={}
    if arm=="gated":
        torch.manual_seed(seed)
        ref=Model(registry,key,"RGB").cuda().eval()
        sample=next(iter(loads["validation"]))[0].cuda()
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            assert torch.equal(ref(sample),model(sample))
        proof["step_zero_matches_rgb"]=True
        del ref
    torch.manual_seed(seed)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters()),dict(params=[p for n,p in model.named_parameters()
                      if not n.startswith("encoder.")])],lr=4e-4,weight_decay=.05 if key=="dofa" else .01)
    ema=b.old.EMA(model)
    top=[]; log=[]
    total_steps=epochs*len(loads["train"])
    drops=set(np.random.default_rng(seed+300).choice(np.arange(2,total_steps),round(total_steps*.25),replace=False)) if arm=="gated" else set()
    step=0
    start=time.monotonic()
    for ep in range(1,epochs+1):
        model.train()
        lrs=set_schedule(model,opt,ep,epochs)
        for features,target,mask in loads["train"]:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(features.cuda(non_blocking=True),step in drops)
                loss=b.s2.loss_fn(logits,target.cuda(),mask.cuda())
            assert torch.isfinite(loss)
            loss.backward()
            if arm=="gated" and step in (0,1):
                layers=model.projections if step==0 else [p[0] for p in model.methane.stages]
                norms=[float(p.weight.grad.norm()) for p in layers]
                assert min(norms)>0
                proof["step1_projection_l2" if step==0 else "step2_encoder_l2"]=norms
            opt.step()
            ema.update()
            step+=1
        vp,vloss=validation(ema.model,loads["validation"])
        ap=Ranked(groups["validation"],vp,.1,"ellipse").metrics()["ap50_95"]
        key_rank=(ap,-vloss)
        log.append(dict(epoch=ep,validation_loss=vloss,validation_ellipse_ap50_95=ap,eligible=ep>=b.ELIGIBLE,
                        lr_backbone=lrs[0],lr_head=lrs[1]))
        if ep>=b.ELIGIBLE and (len(top)<3 or key_rank>top[-1][0]):
            record=dict(epoch=ep,validation_loss=vloss,validation_ellipse_ap50_95=ap)
            top.append((key_rank,record,b.old.checkpoint(ema.model)))
            top.sort(key=lambda t:t[0],reverse=True)
            top=top[:3]
        if ep%20==0 or ep==epochs:
            print("Foundation fit",key,fold,arm,seed,ep,round(ap,5),round(vloss,5),round(time.monotonic()-start,1),flush=True)
    assert len(top)==3 and min(t[1]["epoch"] for t in top)>=b.ELIGIBLE
    if arm!="RGB":
        for _,record,state in top:
            model.load_state_dict(state,strict=True)
            record["activation"]=native_audit(model,groups["validation"],loads["validation"])
    best=b.old.mean_state(top)
    torch.save(best,out/"best.pt")
    model.load_state_dict(best,strict=True)
    rank=Ranked(groups["train"],predict(model,clean),.1,"ellipse")
    cut=max(b.s2.CUTS,key=lambda c:(rank.metrics(cut=c)["f1"],c))
    test=predict(model,loads["test"])
    evaluate=b.old.evaluate(groups["test"],test,cut)
    missing=predict(model,loads["test"],True) if arm=="gated" else None
    activation=native_audit(model,groups["test"],loads["test"]) if arm!="RGB" else {}
    del model,ema,opt
    replay=Model(registry,key,arm,replay=True).cuda()
    replay.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True),strict=True)
    assert predict(replay,loads["test"])==test
    with (out/"best.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    result=dict(architecture=key,fold=fold,arm=arm,seed=seed,epochs=epochs,input_size=b.s2.SIZE,best_epochs=[t[1]["epoch"] for t in top],
        selected_checkpoints=[t[1] for t in top],history=log,threshold=cut,threshold_source="paired_train_unaugmented",
        eligibility=b.ELIGIBLE,ranking="ellipse_ap50_95_then_negative_loss",dropout_steps=len(drops),optimizer_steps=step,
        gradient_proof=proof,activation=activation,test_ids=[r["id"] for r in groups["test"]],predictions=test,
        test=evaluate,replay_exact=True,best_sha256=digest)
    if missing is not None:
        assert predict(replay,loads["test"],True)==missing
        b.s1.write_json(out/"missing.json",dict(result,arm="missing",predictions=missing,test=b.old.evaluate(groups["test"],missing,cut)))
    b.s1.write_json(file,result)
    print("Foundation complete",key,fold,arm,seed,result["best_epochs"],round(evaluate["ellipse"]["ap50"],5),flush=True)


def probability(model,x,missing=False):
    packed=torch.cat([x.flip(dims) if dims else x for dims in b.old.FLIPS],dim=0)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits=model(packed,missing)
        views=logits.sigmoid().chunk(4)
    return torch.stack([p.flip(d) if d else p for p,d in zip(views,b.old.FLIPS,strict=True)]).mean(0)


@torch.inference_mode()
def predict(model,loader,missing=False):
    model.eval()
    out=[]
    for bands,_,mask in loader:
        avg=probability(model,bands.cuda(non_blocking=True),missing)
        out.extend(b.s2.decode(z[0],z[1],s) for z,s in zip(avg.cpu().numpy(),mask.numpy(),strict=True))
    return out


@torch.inference_mode()
def validation(model,loader):
    model.eval()
    predictions=[];total=0.;n=0
    for bands,target,mask in loader:
        avg=probability(model,bands.cuda(non_blocking=True))
        loss=b.s2.loss_fn(avg.clamp(1e-6,1-1e-6).logit(),target.cuda(),mask.cuda())
        total+=float(loss)*len(bands)
        n+=len(bands)
        predictions.extend(b.s2.decode(z[0],z[1],s) for z,s in zip(avg.cpu().numpy(),mask.numpy(),strict=True))
    return predictions,total/n

def run(key,seeds,smoke=False):
    place=OUT/("smoke_packed" if smoke else "")/key
    arrays,geometry=b.setup(place)
    b.s2.SIZE=128 if key=="dformerv2_small" else 224
    registry=Backbones()
    registry.init(key)
    for f in (b.old.FOLDS[:1] if smoke else b.old.FOLDS):
        groups,prepared=b.old.prepare(f,arrays,geometry)
        path=b.PRETRAIN/"methane_ssl"/f.name
        meta=json.loads((path/"provenance.json").read_text())
        forbidden={r["orbit"] for p in ("validation","test") for r in groups[p]}
        assert set(meta["train_flybys"]).isdisjoint(forbidden)
        ssl=torch.load(path/"encoder.pt",weights_only=True,map_location="cpu") if key=="dino" else None
        if smoke:
            groups["test"]=groups["validation"]
        for seed in seeds:
            for arm in ARMS[key]:
                fit(registry,key,f.name,arm,seed,groups,prepared,ssl,place/f.name/arm/f"seed_{seed}",12 if smoke else 60)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch",choices=ARCH)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--extra-seeds",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    b.s1.write_json(OUT/"upstream_provenance.json",provenance())
    for key in ([args.arch] if args.arch else ARCH):
        flag=OUT/("smoke_packed" if args.smoke else "")/key
        flag.mkdir(exist_ok=True,parents=True)
        try:
            run(key,[0] if args.smoke else [3,4] if args.extra_seeds else range(3),args.smoke)
        except Exception as error:
            import traceback
            b.s1.write_json(flag/"status.json",dict(status="incomplete",error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc()))
            traceback.print_exc()
            if args.arch:
                raise
            torch.cuda.empty_cache()
        else:
            b.s1.write_json(flag/"status.json",dict(status="complete",seeds=[0] if args.smoke else list(range(5 if args.extra_seeds else 3))))


if __name__=="__main__":
    main()


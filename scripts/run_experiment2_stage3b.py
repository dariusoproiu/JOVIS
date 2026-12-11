"""Stage 3B continuous checkpoint selection and per-scale activation audit."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

import run_experiment2_stage3 as old
import run_experiment2_stage1 as s1
import run_experiment2_stage2 as s2
from score_experiment2_stage2 import Ranked

PRETRAIN=old.OUT
OUT=Path("outputs/experiment_2_stage3b_fixed")
ARMS=("RGB","early","gated","frozen")
ELIGIBLE=10


def runner_factory(arm,rgb,ssl,replay=False):
    return old.JovisDetector("gated" if arm=="frozen" else arm,rgb,ssl,replay)


@torch.inference_mode()
def validation_loss(model,loader):
    model.eval()
    total=0.
    count=0
    for bands,targets,masks in loader:
        x=bands.cuda(non_blocking=True)
        predictions=[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for dims in old.FLIPS:
                values=model(x.flip(dims) if dims else x).sigmoid()
                predictions.append(values.flip(dims) if dims else values)
        pooled=torch.stack(predictions).mean(0)
        logits=pooled.clamp(1e-6,1-1e-6).logit()
        value=s2.loss_fn(logits,targets.cuda(),masks.cuda())
        total+=float(value)*len(bands)
        count+=len(bands)
    return total/count


@torch.inference_mode()
def fusion_audit(model,rows,loader):
    """Report effective gate and actual additive feature change at each scale."""
    model.eval()
    all_stats=defaultdict(list)
    current={}
    hooks=[]
    for i,(gate,project) in enumerate(zip(model.gates,model.projections,strict=True)):
        def on_gate(_layer,args,result,index=i):
            current[index,"gate"]=result.float().sigmoid()*args[0][:,-1:].float()
        def on_proj(_layer,_args,result,index=i):
            current[index,"projection"]=result.float()
        hooks.extend((gate.register_forward_hook(on_gate),project.register_forward_hook(on_proj)))
    offset=0
    try:
        for bands,_,_ in loader:
            x=bands.cuda(non_blocking=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                full=model(x)
                without=model(x,True)
            dif=(full-without).abs().flatten(1).mean(1).tolist()
            for b,d in enumerate(dif):
                row=rows[offset+b]
                all_stats[row["orbit"]].append(dict(window=row["id"],logit_mae=d,
                    gate=[float(current[i,"gate"][b].mean()) for i in range(3)],
                    fusion_rms=[float((current[i,"gate"][b]*current[i,"projection"][b]).square().mean().sqrt()) for i in range(3)]))
            offset+=len(bands)
    finally:
        for handle in hooks:
            handle.remove()
    return dict(proj_weight_l2=[float(p.weight.norm()) for p in model.projections],
        proj_bias_l2=[float(p.bias.norm()) for p in model.projections],
        flyby={str(k):dict(windows=len(v),mean_gate=np.mean([x["gate"] for x in v],axis=0).tolist(),
            fusion_rms=np.mean([x["fusion_rms"] for x in v],axis=0).tolist(),
            mean_logit_mae=float(np.mean([x["logit_mae"] for x in v])),
            windows_changed=sum(x["logit_mae"]>0 for x in v)) for k,v in sorted(all_stats.items())})


@torch.inference_mode()
def early_fusion_audit(model,rows,loader):
    model.eval()
    errors=defaultdict(list)
    offset=0
    for bands,_,_ in loader:
        x=bands.cuda(non_blocking=True)
        without=x.clone()
        without[:,3:]=0
        with torch.autocast("cuda",dtype=torch.bfloat16):
            difference=(model(x)-model(without)).abs().flatten(1).mean(1).tolist()
        for row,d in zip(rows[offset:offset+len(x)],difference,strict=True):
            errors[row["orbit"]].append(d)
        offset+=len(x)
    norms=model.stem.weight[:,3:].square().sum((0,2,3)).sqrt().tolist()
    return dict(extra_input_weight_l2=norms,flyby={
        str(orbit):dict(windows=len(values),mean_logit_mae=float(np.mean(values)),
                        windows_changed=sum(d>0 for d in values))
        for orbit,values in sorted(errors.items())})



def fit(fold,arm,seed,groups,prepared,rgb,ssl,epochs,out,factory=runner_factory,
        eligibility=ELIGIBLE,ranking="loss",diagnostic=True,exact_logits=False):
    out.mkdir(exist_ok=True,parents=True)
    file=out/"result.json"
    if file.exists():
        return
    variant="A" if arm=="RGB" else "C"
    has_gate=arm in ("gated","frozen") and diagnostic
    batches={p:old.loaders(s2.Windows(rows,prepared,variant,p=="train",seed),p=="train",seed)
             for p,rows in groups.items()}
    clean=old.loaders(s2.Windows(groups["train"],prepared,variant,False,seed),False)
    torch.manual_seed(seed)
    model=factory(arm,rgb,ssl).cuda().eval()
    if arm!="RGB":
        torch.manual_seed(seed)
        ref=factory("RGB",rgb,ssl).cuda().eval()
        sample=next(iter(batches["validation"]))[0].cuda()
        with torch.inference_mode():
            assert torch.equal(ref(sample[:,:3].contiguous()),model(sample)),(fold,arm,seed,"fp32")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                assert torch.equal(ref(sample[:,:3].contiguous()),model(sample)),(fold,arm,seed,"bf16")
        del ref
    torch.manual_seed(seed)
    ema=old.EMA(model)
    freeze=arm=="frozen"
    backbone=list(model.encoder.parameters())
    initial=[v.detach().cpu().clone() for v in backbone] if freeze else None
    optimizer=torch.optim.AdamW([dict(params=backbone,lr=2e-5 if freeze else 7e-5),
        dict(params=[v for n,v in model.named_parameters() if not n.startswith("encoder.")],lr=4e-4)])
    schedule=old.warmup_cosine(optimizer,max(6,epochs))
    total_steps=epochs*len(batches["train"])
    dropout=np.zeros(total_steps,dtype=bool)
    if has_gate:
        chosen=np.random.default_rng(seed+300).choice(np.arange(2,total_steps),size=round(total_steps*.25),replace=False)
        dropout[chosen]=True
    top=[]; history=[]; proof={}; steps=0
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train()
        if freeze:
            enabled=epoch>20
            model.encoder.requires_grad_(enabled)
            if not enabled:
                model.encoder.eval()
            if epoch==21:
                assert all(torch.equal(x,y.detach().cpu()) for x,y in zip(initial,backbone,strict=True))
                proof["frozen_backbone_exact_through_epoch20"]=True
        losses=[]
        for bands,targets,masks in batches["train"]:
            z,y,v=bands.cuda(non_blocking=True),targets.cuda(non_blocking=True),masks.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=s2.loss_fn(model(z,bool(dropout[steps])),y,v)
            assert torch.isfinite(value)
            value.backward()
            if has_gate and steps<=1:
                layers=model.projections if steps==0 else [stage[0] for stage in model.methane.stages]
                norms=[float(layer.weight.grad.norm()) for layer in layers]
                assert min(norms)>0 and all(math.isfinite(x) for x in norms)
                proof["step1_projection_l2" if steps==0 else "step2_encoder_l2"]=norms
            if diagnostic and arm=="early" and (steps==0 or (exact_logits and steps==1)):
                norms=model.stem.weight.grad[:,3:].square().sum((0,2,3)).sqrt().tolist()
                assert min(norms)>0
                proof[f"step{steps+1}_extra_input_l2"]=norms
            optimizer.step()
            ema.update()
            steps+=1
            losses.append(value.detach())
        schedule.step()
        loss=validation_loss(ema.model,batches["validation"])
        assert math.isfinite(loss)
        ap=None
        if ranking=="ap_loss":
            preds=old.predict_tta(ema.model,batches["validation"])
            ap=Ranked(groups["validation"],preds,.1,"ellipse").metrics()["ap50_95"]
        want=(-loss,) if ap is None else (ap,-loss)
        record=dict(epoch=epoch,train_loss=float(torch.stack(losses).mean()),validation_loss=loss,eligible=epoch>=eligibility)
        if ap is not None:
            record["validation_ellipse_ap50_95"]=ap
        history.append(record)
        if epoch>=eligibility and (len(top)<3 or want>top[-1][0]):
            record=dict(epoch=epoch,validation_loss=loss,validation_ellipse_ap50_95=ap)
            if has_gate:
                audit=fusion_audit(ema.model,groups["validation"],batches["validation"])
                record.update(activation=audit)
            top.append((want,record,old.checkpoint(ema.model)))
            top.sort(key=lambda t:t[0],reverse=True)
            top=top[:3]
        if epoch%20==0 or epoch==epochs:
            print("Fit",fold,arm,seed,epoch,"v_loss",round(loss,5),"sec",round(time.monotonic()-start,1),flush=True)
    assert len(top)==3 and min(x[1]["epoch"] for x in top)>=eligibility
    best=old.mean_state(top)
    torch.save(best,out/"best.pt")
    model.load_state_dict(best,strict=True)
    rank=Ranked(groups["train"],old.predict_tta(model,clean),.1,"ellipse")
    cut=max(s2.CUTS,key=lambda c:(rank.metrics(cut=c)["f1"],c))
    pv=old.predict_tta(model,batches["validation"])
    result=dict(fold=fold,arm=arm,seed=seed,epochs=epochs,best_epochs=[e[1]["epoch"] for e in top],
        selected_checkpoints=[e[1] for e in top],history=history,ranking=ranking,eligibility=eligibility,
        validation_loss=validation_loss(model,batches["validation"]),
        validation_ellipse_ap50=Ranked(groups["validation"],pv,cut,"ellipse").metrics()["ap50"],
        threshold=cut,threshold_source="paired_train_unaugmented",test_ids=[r["id"] for r in groups["test"]],
        step_zero_exact=True,gradient_proof=proof,dropout_steps=int(dropout.sum()),optimizer_steps=steps)
    def record(net,missing=False):
        hashes=[]
        def capture(_module,_args,logits):
            data=logits.detach().cpu().contiguous().view(torch.uint8).numpy()
            hashes.append(hashlib.sha256(data).hexdigest())
        hook=net.register_forward_hook(capture) if exact_logits else None
        try:
            predictions=old.predict_tta(net,batches["test"],missing)
        finally:
            if hook is not None:
                hook.remove()
        return predictions,hashes

    test,test_hashes=record(model)
    if exact_logits:
        result["test_logit_sha256"]=test_hashes
    result["predictions"]=test
    result["test"]=old.evaluate(groups["test"],test,cut)
    missing,missing_hashes=record(model,True) if arm=="gated" and diagnostic else (None,[])
    if has_gate:
        result["activation"]=fusion_audit(model,groups["test"],batches["test"])
        assert min(result["activation"]["proj_weight_l2"])>0
    if exact_logits and arm=="early":
        result["activation"]=early_fusion_audit(model,groups["test"],batches["test"])
    del model,ema,optimizer
    replay=factory(arm,None,None,True).cuda()
    replay.load_state_dict(torch.load(out/"best.pt",weights_only=True,map_location="cpu"),strict=True)
    assert record(replay)==(test,test_hashes)
    if missing is not None:
        assert record(replay,True)==(missing,missing_hashes)
        missing_result=dict(result,arm="missing",predictions=missing,
            test=old.evaluate(groups["test"],missing,cut),replay_exact=True)
        if exact_logits:
            missing_result["test_logit_sha256"]=missing_hashes
        s1.write_json(out/"missing.json",missing_result)
    with (out/"best.pt").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    s1.write_json(file,dict(result,replay_exact=True,best_sha256=digest,seconds=round(time.monotonic()-start,1)))
    print("Fixed complete",fold,arm,seed,result["best_epochs"],round(result["test"]["ellipse"]["ap50"],4),
          round(time.monotonic()-start,1),flush=True)


def setup(out):
    old.configure()
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    old.OUT=out
    fixed=s1.scene_records(s1.FIXED)
    native=s1.read_arrays(fixed)
    geometry=json.loads((s1.OUT/"angles.json").read_text())
    return native,geometry


def weights():
    old.OUT=PRETRAIN
    return old.starter(True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    rgb=weights()
    arrays,geometry=setup(OUT)
    for fold in (old.FOLDS[:1] if args.smoke else old.FOLDS):
        groups,prepared=old.prepare(fold,arrays,geometry)
        path=PRETRAIN/"methane_ssl"/fold.name
        meta=json.loads((path/"provenance.json").read_text())
        forbidden={r["orbit"] for part in ("validation","test") for r in groups[part]}
        assert set(meta["train_flybys"]).isdisjoint(forbidden) and set(meta["forbidden_flybys"])==forbidden
        ssl=torch.load(path/"encoder.pt",weights_only=True,map_location="cpu")
        if args.smoke:
            groups["test"]=groups["validation"]
        for seed in ([0] if args.smoke else range(5)):
            for arm in (("gated","frozen") if args.smoke else ARMS):
                fit(fold.name,arm,seed,groups,prepared,rgb,ssl,12 if args.smoke else 80,
                    OUT/("smoke" if args.smoke else "detector")/fold.name/arm/f"seed_{seed}")


if __name__=="__main__":
    main()


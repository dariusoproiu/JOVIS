
"""Stage 5, Stage 3B ConvNeXt detector initialized with DINOv3 filters."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import timm
import torch

import pretrain_experiment2_stage3_rgb as pre
import run_experiment2_stage3b as b
from score_experiment2_stage2 import Ranked

OUT=Path("outputs/experiment_2_stage5_dinov3_jupiter")
STAGE3B=b.OUT
NAME="convnext_tiny.dinov3_lvd1689m"
WEIGHTS=Path(r"D:\Work\Development\Tools\JOVIS-Stage4\dinov3_convnext_tiny.pt")
BEST="best_dinov3_jupiter_rgb_fpn.pt"
SIZE=256


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def initialize():
    """Map all DINOv3 parameters to the unchanged Stage 3B backbone."""
    archived=next(r for r in json.loads(
        Path("outputs/experiment_2_stage4_foundation/upstream_provenance.json").read_text())
        if r["name"]==WEIGHTS.name)
    assert archived["sha256"]==digest(WEIGHTS)
    source=timm.create_model(NAME,pretrained=False,features_only=True)
    source.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True),strict=True)
    torch.manual_seed(0)
    model=b.s2.DenseDetector("convnext_tiny",0,False)
    state=source.state_dict()
    remapped={}
    for key,value in state.items():
        first,_,rest=key.partition(".")
        if first.startswith("stem_"):
            target=f"features.0.{first[-1]}.{rest}"
        else:
            stage=int(first[-1])
            group,index,suffix=rest.split(".",2)
            if group=="downsample":
                target=f"features.{2*stage}.{index}.{suffix}"
            else:
                assert group=="blocks"
                if suffix=="gamma":
                    target=f"features.{2*stage+1}.{index}.layer_scale"
                    value=value[:,None,None]
                else:
                    name,field=suffix.rsplit(".",1)
                    position={"conv_dw":0,"norm":2,"mlp.fc1":3,"mlp.fc2":5}[name]
                    target=f"features.{2*stage+1}.{index}.block.{position}.{field}"
        assert target not in remapped
        remapped[target]=value
    model.encoder.load_state_dict(remapped,strict=True)
    assert len(remapped)==len(state)
    source.cuda().eval()
    model.cuda().eval()
    with torch.inference_mode():
        image=torch.rand((2,3,SIZE,SIZE),device="cuda",generator=torch.Generator(device="cuda").manual_seed(5))
        expected=source(image)
        observed=[]
        for i,layer in enumerate(model.encoder.features):
            image=layer(image)
            if i%2:
                observed.append(image)
        errors=[float((a-c).abs().max()) for a,c in zip(expected,observed,strict=True)]
        for a,c in zip(expected,observed,strict=True):
            torch.testing.assert_close(a,c,rtol=3e-4,atol=1e-4)
    b.s1.write_json(OUT/"dinov3_provenance.json",dict(arch=NAME,tensors=len(remapped),input_size=SIZE,
        fp32_max_error_by_scale=errors,source=archived))
    return model


def pretrain():
    path,rows=pre.rgb_rows("rgb_geometry")
    train,validation=pre.split(rows)
    previous=json.loads((b.PRETRAIN/"pretrain_rgb_15flyby/training.json").read_text())
    assert {r["orbit"] for r in rows}.isdisjoint(pre.EXP2)
    for part,selection in (("train",train),("validation",validation)):
        assert sorted({r["orbit"] for r in selection})==previous[f"{part}_flybys"]
        assert len(selection)==previous[f"{part}_images"]
        assert sum(len(r["objects"]) for r in selection)==previous[f"{part}_vortices"]
    manifest=path/"stage3_disjoint_manifest.jsonl"
    print("Exact Stage 3 Jupiter split",len(train),len(validation),digest(manifest),flush=True)
    b.s1.write_json(OUT/"pretrain_split.json",dict(manifest=str(manifest),sha256=digest(manifest),
        **{k:v for k,v in previous.items() if k.startswith(("train_","validation_"))}))
    pre.OUT=OUT
    return pre.train(previous["max_epochs"],previous["plateau_patience"],initialize,BEST)


def verified_fold(fold,arrays,angles,out):
    groups,prepared=b.old.prepare(fold,arrays,angles)
    current=out/f"{fold.name}_preprocessing.json"
    assert current.read_bytes()==(STAGE3B/current.name).read_bytes(),fold.name
    for bands,score,target in prepared.values():
        invalid=bands[6]==0
        assert (bands[3:6,invalid]==0).all() and score.dtype==bool
        assert bands.shape==(7,SIZE,SIZE) and target.shape==(2,SIZE,SIZE)
    return groups,prepared


def transfer(checkpoint,arrays,angles):
    result_path=OUT/"zero_shot_transfer.json"
    if result_path.exists():
        return
    path,data=pre.rgb_rows("rgb_geometry")
    training,_=pre.split(data)
    ds=pre.RGBWindows(path,sorted(training,key=lambda r:r["id"])[::31],False)
    model=b.runner_factory("RGB",None,None,True).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    predicted=b.old.predict_tta(model,pre.loaders(ds,False))
    ranked=Ranked(ds.scaled,predicted,.1,"ellipse")
    cut=max(b.s2.CUTS,key=lambda c:(ranked.metrics(cut=c)["f1"],c))
    rows=[]; predictions=[]
    for fold in b.old.FOLDS:
        groups,prepared=verified_fold(fold,arrays,angles,OUT)
        test=groups["test"]
        loader=pre.loaders(b.s2.Windows(test,prepared,"A",False,0),False)
        rows.extend(test)
        predictions.extend(b.old.predict_tta(model,loader))
    assert len({r["id"] for r in rows})==81 and sum(len(r["objects"]) for r in rows)==72
    prior=json.loads((b.PRETRAIN/"pretrain_rgb_15flyby/zero_shot_transfer.json").read_text())["jupiter_pretrained"]
    scores=b.old.evaluate(rows,predictions,cut)
    reference=dict(box_ap50=prior["box"]["ap50"],ellipse_ap50=prior["ellipse"]["ap50"],ellipse_f1=prior["ellipse"]["f1"])
    b.s1.write_json(result_path,dict(**scores,reference=reference,threshold=cut,
        threshold_source="same_disjoint_jupiter_training_subset_as_stage3",test_ids=[r["id"] for r in rows],
        predictions=predictions,checkpoint_sha256=digest(checkpoint)))
    print("Stage 5 zero shot",scores["box"]["ap50"],scores["ellipse"]["ap50"],scores["ellipse"]["f1"],flush=True)


def paired():
    arrays,angles=b.setup(OUT)
    checkpoint=OUT/"pretrain_rgb_15flyby"/BEST
    transfer(checkpoint,arrays,angles)
    rgb=torch.load(checkpoint,map_location="cpu",weights_only=True)
    for fold in b.old.FOLDS:
        groups,prepared=verified_fold(fold,arrays,angles,OUT)
        folder=b.PRETRAIN/"methane_ssl"/fold.name
        meta=json.loads((folder/"provenance.json").read_text())
        forbidden={r["orbit"] for part in ("validation","test") for r in groups[part]}
        assert set(meta["train_flybys"]).isdisjoint(forbidden) and set(meta["forbidden_flybys"])==forbidden
        ssl_path=folder/"encoder.pt"
        ssl=torch.load(ssl_path,map_location="cpu",weights_only=True)
        b.s1.write_json(OUT/f"{fold.name}_ssl_provenance.json",dict(meta,sha256=digest(ssl_path)))
        for seed in range(5):
            for arm in b.old.ARMS:
                b.fit(fold.name,arm,seed,groups,prepared,rgb,ssl,80,
                      OUT/"detector"/fold.name/arm/f"seed_{seed}",exact_logits=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain-only",action="store_true")
    args=parser.parse_args()
    b.old.configure()
    cv2.setNumThreads(1)
    assert b.s2.SIZE==SIZE
    OUT.mkdir(exist_ok=True,parents=True)
    pretrain()
    if not args.pretrain_only:
        paired()


if __name__=="__main__":
    main()

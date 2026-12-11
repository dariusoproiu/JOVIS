"""Verify Stage 4 and merge scientifically matched cross-stage results."""
import csv
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

import report_experiment2_stage3 as report
import run_experiment2_stage4 as stage
from score_experiment2_stage2 import Ranked,match

ROOT=Path("outputs")


def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_run(path,missing=False):
    r=report.read(path/("missing.json" if missing else "result.json"))
    assert r["replay_exact"]
    digest=r.get("best_sha256")
    if missing and digest is None:
        digest=report.read(path/"result.json")["best_sha256"]
    with (path/"best.pt").open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    return r


def stage2_permutation(rows,architecture):
    runs={}
    for fold in stage.b.old.FOLDS:
        for seed in range(3):
            for arm in ("A","B","C"):
                path=ROOT/"experiment_2_stage2"/architecture/fold.name/arm/f"seed_{seed}"
                runs[fold.name,seed,arm]=read_run(path)
    ranked={(arm,seed):report.StableRank(*report.datum(runs,rows,seed,arm),"ellipse")
            for arm in ("A","B","C") for seed in range(3)}
    result={}
    for arm in ("B","C"):
        pairs=[(ranked["A",seed],ranked[arm,seed]) for seed in range(3)]
        observed=np.mean([b.metrics()["ap50"]-a.metrics()["ap50"] for a,b in pairs])
        counts=0
        for assignment in product((False,True),repeat=9):
            swap=np.asarray(assignment,dtype=bool)
            delta=np.mean([report.PermutedRank(a,b,~swap).metrics()["ap50"]
                           -report.PermutedRank(a,b,swap).metrics()["ap50"] for a,b in pairs])
            counts+=abs(delta)>=abs(observed)-1e-12
        result[arm]=counts/512
    return result


def historical(rows):
    stage2=read_csv(ROOT/"experiment_2_stage2/comparison.csv")
    stage3=read_csv(ROOT/"experiment_2_stage3/master_stage3.csv")
    stage3b=read_csv(ROOT/"experiment_2_stage3b_fixed/master_stage3.csv")
    probabilities={arch:stage2_permutation(rows,arch) for arch in sorted({r["architecture"] for r in stage2})}
    return [dict(r,stage="Stage 2",arm=r["variant"],seeds=3,pretraining="ImageNet-1K",
                 delta_vs_rgb=r["paired_delta"],paired_permutation_p=(
                    probabilities[r["architecture"]].get(r["variant"],"")
                    if (r["kind"],r["metric"])==("ellipse","ap50") else "")) for r in stage2]+[
            dict(r,stage=phase,architecture="convnext_tiny",seeds=5,
                 pretraining="ImageNet + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms")
            for phase,entries in (("Stage 3",stage3),("Stage 3B",stage3b)) for r in entries]


def pooled(entries,rows,seed,arm,metric="ap50"):
    return Ranked(*report.datum(entries,rows,seed,arm),"ellipse").metrics()[metric]


def collect(key,seeds,rows):
    root=stage.OUT/key
    for fold in stage.b.old.FOLDS:
        name=f"{fold.name}_preprocessing.json"
        assert (root/name).read_bytes()==(ROOT/"experiment_2_stage3b_fixed"/name).read_bytes(),(key,fold.name)
    arms=(*stage.ARMS[key],"missing") if key=="dino" else stage.ARMS[key]
    entries={}
    for fold in stage.b.old.FOLDS:
        for seed in seeds:
            for arm in arms:
                path=root/fold.name/("gated" if arm=="missing" else arm)/f"seed_{seed}"
                r=read_run(path,arm=="missing")
                assert r["epochs"]==60 and min(r["best_epochs"])>=10
                expected=[q["epoch"] for q in sorted([q for q in r["history"] if q["eligible"]],
                    key=lambda q:(-q["validation_ellipse_ap50_95"],q["validation_loss"]))[:3]]
                assert r["best_epochs"]==expected
                assert r["threshold_source"]=="paired_train_unaugmented"
                assert r["test_ids"]==[x["id"] for x in stage.b.s1.scene_records(fold) if x["split"]=="test"]
                for kind in ("box","ellipse"):
                    assert Ranked([rows[k] for k in r["test_ids"]],r["predictions"],r["threshold"],kind).metrics()==r["test"][kind]
                if arm=="gated":
                    assert min(r["gradient_proof"]["step1_projection_l2"])>0
                    assert min(r["gradient_proof"]["step2_encoder_l2"])>0
                entries[fold.name,seed,arm]=r
    return entries,arms


def collect_baseline(arm,seeds):
    root=ROOT/"experiment_2_stage3b_fixed"
    entries={}
    for fold in stage.b.old.FOLDS:
        for seed in seeds:
            path=root/("refiner" if arm.startswith("refiner") else "detector")/fold.name/("gated" if arm=="missing" else arm)/f"seed_{seed}"
            entries[fold.name,seed,arm]=read_run(path,arm=="missing")
    return entries


def paired_cross(candidate,arm,baseline,base_arm,rows):
    seeds=(0,1,2)
    a=[Ranked(*report.datum(baseline,rows,s,base_arm),"ellipse") for s in seeds]
    m=[Ranked(*report.datum(candidate,rows,s,arm),"ellipse") for s in seeds]
    point=np.mean([v.metrics()["ap50"]-u.metrics()["ap50"] for u,v in zip(a,m,strict=True)])
    rng=np.random.default_rng(20261211)
    draws=rng.multinomial(9,[1/9]*9,size=2000)
    seed_draws=rng.multinomial(3,[1/3]*3,size=2000)
    vals=[float(s@np.array([v.metrics(f)["ap50"]-u.metrics(f)["ap50"] for u,v in zip(a,m,strict=True)])/3)
          for f,s in zip(draws,seed_draws,strict=True)]
    return dict(paired_delta=float(point),ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)))


def summarize_stage4(rows,base_arm,baseline,base_mean,expand):
    full=[]; entries_all={}; decision=[]; epoch=[]; activation=[]; broken=[]
    for key in stage.ARCH:
        root=stage.OUT/key
        status=root/"status.json"
        status_data=report.read(status) if status.exists() else {}
        if status_data.get("status")!="complete":
            broken.append(dict(architecture=key,reason=status_data.get("error","No completed run")))
            continue
        seeds=tuple(status_data["seeds"])
        entries,arms=collect(key,seeds,rows)
        leaders=[(np.mean([pooled(entries,rows,s,arm) for s in (0,1,2)]),arm) for arm in stage.ARMS[key]]
        point,leader=max(leaders)
        interval=paired_cross(entries,leader,baseline,base_arm,rows)
        qualified=point>base_mean and interval["ci_low"]>0
        record=dict(architecture=key,initial_best_arm=leader,initial_mean=float(point),reference_arm=base_arm,
                    reference_five_seed_mean=base_mean,**interval,eligible_for_expansion=bool(qualified),final_seeds=len(seeds))
        if expand and qualified and len(seeds)==3:
            try:
                stage.run(key,[3,4])
                entries,arms=collect(key,range(5),rows)
                seeds=tuple(range(5))
                record["final_seeds"]=5
                stage.b.s1.write_json(status,dict(status="complete",seeds=list(seeds)))
            except Exception as error:
                record["expansion_error"]=f"{type(error).__name__}: {error}"
        decision.append(record)
        report.OUT=root
        report.ARMS=arms
        report.SEEDS=seeds
        summary,per=report.summary({(arm,seed):report.datum(entries,rows,seed,arm) for arm in arms for seed in seeds})
        origin={"dofa":"DOFA-MAE EO","dino":"DINOv3 ConvNeXt-Tiny or DINOv2-reg + fold-safe methane SSL",
                "dformerv2_small":"DFormerv2-S ImageNet-1K RGB-D"}[key]
        if key=="dino":
            probe=report.read(stage.OUT/"dependency_probe.json")
            origin=probe["dino"]+" + fold-safe methane SSL for gated arm"
        full.extend(dict(r,stage="Stage 4",architecture=key,seeds=len(seeds),pretraining=origin) for r in summary)
        entries_all[key]=dict(entries=entries,arms=arms,seeds=seeds,summary=summary,per=per)
        for (f,s,arm),r in entries.items():
            epoch.append(dict(architecture=key,fold=f,seed=s,arm=arm,epochs="|".join(map(str,r["best_epochs"])),
                ellipse_ap50_95="|".join(str(snap["validation_ellipse_ap50_95"]) for snap in r["selected_checkpoints"]),
                validation_loss="|".join(str(snap["validation_loss"]) for snap in r["selected_checkpoints"])))
            if arm=="missing":
                continue
            for snap in r["selected_checkpoints"]+[dict(epoch="averaged",activation=r["activation"])]:
                audit=snap.get("activation",{})
                for orbit,v in audit.get("flyby",{}).items():
                    activation.append(dict(architecture=key,fold=f,seed=s,arm=arm,epoch=snap["epoch"],flyby=orbit,
                        partition="test" if snap["epoch"]=="averaged" else "validation",
                        windows=v["windows"],logit_mae=v["mean_logit_mae"],windows_changed=v["windows_changed"],
                        methane_patch_kernel_l2=audit.get("methane_patch_kernel_l2"),
                        residual_projection_l2="|".join(map(str,audit.get("residual_projection_l2",[]))),
                        depth_attention_l2=audit.get("depth_attention_l2"),
                        mean_gates="|".join(map(str,v.get("mean_gate",[]))),
                        gate_projection_l2="|".join(map(str,audit.get("proj_weight_l2",[]))),
                        gate_projection_bias_l2="|".join(map(str,audit.get("proj_bias_l2",[]))),
                        fusion_rms="|".join(map(str,v.get("fusion_rms",[])))))
    stage.b.s1.write_json(stage.OUT/"seed_expansion_audit.json",dict(decisions=decision,skipped_tracks=broken))
    if epoch:
        report.dump(stage.OUT/"selected_epochs.csv",epoch)
    if activation:
        report.dump(stage.OUT/"methane_activation.csv",activation)
    return full,entries_all,broken,decision


def stratified(entries,arm,seeds,rows):
    path=ROOT/"experiment_2_stage3/phenotyping/vortex_phenotypes_table.csv"
    phen={(r["window"],int(r["object_index"])):r for r in read_csv(path)}
    arrays=stage.b.s1.read_arrays(list(rows.values()))
    from report_experiment2_stage1 import measurements
    thresholds={}
    for fold in stage.b.old.FOLDS:
        objects=[x for r in stage.b.s1.scene_records(fold) if r["split"]=="train" for x in measurements(r,arrays[r["id"]])]
        thresholds[fold.name]=np.median([v[2] for v in objects if v[2] is not None])
    results={}
    for seed in seeds:
        for fold in stage.b.old.FOLDS:
            r=entries[fold.name,seed,arm]
            for ident,prediction in zip(r["test_ids"],r["predictions"],strict=True):
                kept=[p for p in prediction if p["score"]>=r["threshold"]]
                _,_,hits,_=match(rows[ident],kept,"ellipse")
                for i,v in enumerate(measurements(rows[ident],arrays[ident])):
                    ch4=float(phen[ident,i]["methane_contrast"])
                    methane="Bright" if ch4>=1 else "Dark" if ch4<=-1 else "Neutral"
                    rgb=("Visible contrast unavailable" if v[2] is None else
                         "Low visible contrast" if v[2]<=thresholds[fold.name] else "High visible contrast")
                    for bucket in (methane,rgb):
                        results.setdefault(bucket,{}).setdefault(seed,[]).append(int(i in hits))
    return {bucket:(len(next(iter(items.values()))),float(np.mean([np.mean(hit) for hit in items.values()])),
                   float(np.std([np.mean(hit) for hit in items.values()],ddof=1))) for bucket,items in results.items()}


def metric_cell(r):
    value=None if r["mean"] in (None,"") else float(r["mean"])
    deviation=None if r["std"] in (None,"") else float(r["std"])
    return report.fmt(value) if value is None else f"{report.fmt(value)} \u00b1 {report.fmt(deviation)}"



def print_master(entries,stem="master_benchmark"):
    name_map={"A":"RGB","B":"Raw methane","C":"Detrended methane","RGB":"RGB","early":"Early fusion","gated":"Gated methane","missing":"Methane missing",
              "frozen":"Frozen-RGB gated","refiner_rgb":"RGB refiner","refiner_gated":"Gated refiner",
              "raw":"Raw methane","detrended":"Detrended methane","depth":"CH4 geometry proxy"}
    arch_names={"resnet34":"ResNet34-FPN","convnext_tiny":"ConvNeXt-Tiny-FPN",
                "dofa":"DOFA-Base/16 FPN","dformerv2_small":"DFormerv2-S FPN"}
    columns=(("box","ap50","Box AP@50"),("ellipse","ap50","Ellipse AP@50"),("ellipse","ap75","Ellipse AP@75"),
        ("ellipse","ap50_95","Ellipse AP@50:95"),("ellipse","f1","Ellipse F1"),("ellipse","ellipse_iou","Ellipse IoU"),
        ("ellipse","center_px","Center error (px)"),("ellipse","angle_deg","Angle error (deg)"))
    representation={}
    for v in entries:
        group=(v["stage"],v["architecture"],v["pretraining"],v["arm"],v["seeds"])
        representation.setdefault(group,{})[v["kind"],v["metric"]]=v
    result=[]
    for (phase,arch,pretrain,arm,seeds),metrics in representation.items():
        scores={title:metric_cell(metrics[kind,name]) for kind,name,title in columns}
        ap=metrics["ellipse","ap50"]
        delta=ap["delta_vs_rgb"]
        interval=f'{float(delta):+.4f} [{float(ap["ci_low"]):+.4f}, {float(ap["ci_high"]):+.4f}]' if delta not in ("",None) else "—"
        p=ap["paired_permutation_p"]
        display_arch=arch_names.get(arch,arch)
        if arch=="dino":
            display_arch=("DINOv3 ConvNeXt-Tiny FPN" if "dinov3" in pretrain else "DINOv2-reg ViT-S/14 FPN")
        if arm.startswith("refiner"):
            display_arch+=" + ResNet18 ellipse refiner"
        variant=("Zero-depth RGB control" if arch=="dformerv2_small" and arm=="RGB" else name_map.get(arm,arm))
        result.append(dict(Stage=phase,Architecture=display_arch,**{"Pretraining Source":pretrain,"Input Variant":variant,
            "Seeds":seeds,**scores,"Paired Δ Ellipse AP@50 vs RGB [95% CI]":interval,
            "Permutation p":f"{float(p):.4f}" if p not in ("",None) else "—"}))
    report.dump(stage.OUT/f"{stem}.csv",result)
    fields=list(dict.fromkeys(k for row in entries for k in row))
    report.dump(stage.OUT/"master_metrics_long.csv",[{k:row.get(k) for k in fields} for row in entries])
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand",action="store_true")
    args=parser.parse_args()
    rows={r["id"]:r for r in stage.b.s1.scene_records(stage.b.s1.FIXED)}
    base=historical(rows)
    top=max((r for r in base if r["stage"]=="Stage 3B" and r["kind"]=="ellipse" and r["metric"]=="ap50"),
            key=lambda r:float(r["mean"]))
    baseline=collect_baseline(top["arm"],range(5))
    full,all_models,broken,decision=summarize_stage4(rows,top["arm"],baseline,float(top["mean"]),args.expand)
    master=print_master(base+full)
    lines=["# Experiment 2 Stage 4 · Master cross-stage benchmark","",
           "All rows use the same four grouped folds and pool 81 windows and 72 vortices per seed. "
           "Reported intervals compare with the same architecture’s RGB arm. Stage 4 uses three seeds initially. "
           "A track expands to five only if its best initial arm exceeds the Stage 3B best five-seed mean and the matched seeds 0–2 bootstrap lower bound is positive.",
           "", "Stage 2 permutation p-values for ellipse AP@50 were recomputed from its saved out-of-fold predictions. All stages use exact flyby permutations for the table. Stage 2 selected its operating cut on validation, and Stages 3, 3B and 4 used unaugmented fold-training predictions. The table retains each stage's operating point for F1 and matched geometry.",
           "", "## Matched benchmarks",""]
    report.table(lines,list(master[0]),[list(r.values()) for r in master])
    best_detector=max((r for r in base if r["stage"]=="Stage 3B" and r["kind"]=="ellipse"
                       and r["metric"]=="ap50" and not r["arm"].startswith("refiner")),key=lambda r:float(r["mean"]))
    lines+=["## Verdict","",f'Stage 3B best end-to-end reference: {top["arm"]}, ellipse AP@50 {float(top["mean"]):.4f}. '
            f'The best Stage 3B detector before refinement was {best_detector["arm"]} ({float(best_detector["mean"]):.4f}).',""]
    if full:
        best=max((r for r in full if r["kind"]=="ellipse" and r["metric"]=="ap50"),key=lambda r:r["mean"])
        qualifying=[r for r in decision if r["eligible_for_expansion"]]
        lines.append(f'The highest Stage 4 ellipse AP@50 was {best["mean"]:.4f} ({best["architecture"]}, {best["arm"]}). '
                     f'{len(qualifying)} track(s) met the predefined clear-improvement rule.')
        for trial in decision:
            verdict="clear improvement" if trial["eligible_for_expansion"] else "did not meet the clear-improvement criterion"
            lines.append(f'- {trial["architecture"]}: initial mean {trial["initial_mean"]:.4f}. '
                         f'Matched initial-seed delta {trial["paired_delta"]:+.4f} '
                         f'[{trial["ci_low"]:+.4f}, {trial["ci_high"]:+.4f}]. {verdict.capitalize()}.')
        hypothesis=[r for r in full if r["kind"]=="ellipse" and r["metric"]=="ap50" and r["arm"] not in ("RGB","missing")]
        ordered=sorted(hypothesis,key=lambda r:r["paired_permutation_p"])
        adjusted=0.
        positives=[]
        tests=[]
        for i,r in enumerate(ordered):
            adjusted=max(adjusted,min(1.,(len(ordered)-i)*r["paired_permutation_p"]))
            tests.append(dict(architecture=r["architecture"],arm=r["arm"],paired_delta=r["delta_vs_rgb"],
                              ci_low=r["ci_low"],ci_high=r["ci_high"],raw_permutation_p=r["paired_permutation_p"],
                              holm_adjusted_p=adjusted))
            if r["ci_low"]>0 and adjusted<.05:
                positives.append((r["architecture"],r["arm"]))
        lines+=["",f'{len(positives)} Stage 4 methane contrast(s) showed a positive paired interval and a Holm-adjusted permutation p below 0.05.',""]
        report.dump(stage.OUT/"methane_significance.csv",tests)
        if positives:
            lines.append("Positive Stage 4 contrasts were "+", ".join(f"{arch} ({arm})" for arch,arm in positives)+".")
        historical_gains=[r for r in base if (r["kind"],r["metric"])==("ellipse","ap50")
                          and r["arm"] in ("B","C","early","gated","frozen")
                          and r["paired_permutation_p"] not in ("",None)
                          and r["ci_low"] not in ("",None) and float(r["ci_low"])>0
                          and float(r["paired_permutation_p"])<.05]
        lines.extend(["", "Earlier detector-only RGB+CH4 comparisons with a positive interval and nominal p < 0.05: "
                      + (", ".join(f'{r["stage"]} {r["architecture"]} {r["arm"]}' for r in historical_gains)
                         if historical_gains else "none")+".", ""])
        winner=all_models[best["architecture"]]
        strata_a=stratified(baseline,top["arm"],range(5),rows)
        strata_m=stratified(winner["entries"],best["arm"],winner["seeds"],rows)
        report.dump(stage.OUT/"best_models_contrast.csv",[
            dict(stratum=k,vortices=a[0],stage3b_mean=a[1],stage3b_sd=a[2],
                 stage4_mean=strata_m[k][1],stage4_sd=strata_m[k][2]) for k,a in strata_a.items()])
        lines+=["## Contrast-stratified ellipse recall","",
                "Recall uses matched ellipses at IoU 0.50 and each model's saved confidence cut. "
                "Methane bright and dark denote annulus-normalized contrasts at or beyond +1 and -1 MAD, respectively. "
                "The fold-training median visible contrast separates low and high visible contrast.",""]
        report.table(lines,("Stratum","Vortices","Stage 3B","Best Stage 4"),[
            (k,strata_a[k][0],f"{strata_a[k][1]:.4f} ± {strata_a[k][2]:.4f}",f"{strata_m[k][1]:.4f} ± {strata_m[k][2]:.4f}")
            for k in strata_a])
        per=[]
        for flyby in sorted({r["orbit"] for r in rows.values()}):
            values=[]
            for arm,entries,seeds in ((top["arm"],baseline,range(5)),(best["arm"],winner["entries"],winner["seeds"])):
                r=[Ranked(*report.datum(entries,rows,s,arm),"ellipse") for s in seeds]
                f=np.array([k==flyby for k in r[0].flybys],dtype=int)
                a=[d.metrics(f)["ap50"] for d in r]
                values.extend((float(np.mean(a)),float(np.std(a,ddof=1))))
            per.append((f"PJ{flyby}",*values))
        report.dump(stage.OUT/"best_models_per_flyby.csv",[
            dict(flyby=f,stage3b_mean=a,stage3b_sd=x,stage4_mean=m,stage4_sd=y) for f,a,x,m,y in per])
        lines+=["## Per-flyby ellipse AP@50",""]
        report.table(lines,("Flyby","Stage 3B best","Stage 4 best"),[
            (f,f"{a:.4f} ± {x:.4f}",f"{m:.4f} ± {y:.4f}") for f,a,x,m,y in per])
        lines+=["## Selection and methane adaptation",""]
        audits=read_csv(stage.OUT/"methane_activation.csv")
        runs=[]
        for arch,m in all_models.items():
            selected=[int(epoch) for r in m["entries"].values() for epoch in r["best_epochs"]]
            active=[r for r in audits if r["architecture"]==arch and r["arm"]!="missing" and r["epoch"]=="averaged"]
            by_flyby={r["flyby"] for r in active if int(r["windows_changed"])>0}
            runs.append((arch,min(selected),max(selected),len(by_flyby),sum(int(r["windows_changed"]) for r in active),
                         sum(int(r["windows"]) for r in active)))
        report.table(lines,("Architecture","Min selected epoch","Max selected epoch","Flybys with changes",
                          "Changed window-arm-seed trials","Total window-arm-seed trials"),runs)
    if broken:
        lines+=["## Track failures","",*[f'{r["architecture"]}: {r["reason"]}' for r in broken],""]
    lines+=["## Reproducibility","","DOFA and DINO used 224-pixel inputs. DFormerv2 used native 128-pixel inputs.",
           "The DOFA and DFormerv2 controls received the same decoder validity mask as their methane arms. "
           "All completed Stage 4 rows passed fresh checkpoint reload and exact decoded replay. "
           "Selected epochs and methane forward effects are in the separate audits. "
           "DFormer geometry uses standardized methane radiance as a relative cloud-height proxy.",""]
    (stage.OUT/"master_benchmark.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Cross-stage benchmark complete",flush=True)


if __name__=="__main__":
    main()


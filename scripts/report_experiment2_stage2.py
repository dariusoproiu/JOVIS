"""Aggregate Stage 2 out-of-fold predictions without using the GPU."""
import csv
from collections import defaultdict
import hashlib
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

import run_experiment2_stage1 as s1
from report_experiment2_stage1 import measurements
from run_experiment2_stage2 import ARCHITECTURES, CHANNELS, OUT
from score_experiment2_stage2 import DETECTION, GEOMETRY, Ranked, ellipse_values, match, polygon

ARMS=list(CHANNELS)
KINDS=("box","ellipse")
NAMES=dict(ap50="AP@50",ap75="AP@75",ap50_95="AP@50:95",f1="F1",precision="Precision",
           recall="Recall",fp_window="FP/window",ellipse_iou="Ellipse IoU",center_px="Center error (px)",
           major_pct="Major-axis error (%)",minor_pct="Minor-axis error (%)",angle_deg="Orientation error (°)")
TRACKS={a: a.replace("_"," ").replace("tiny","Tiny") for a in ARCHITECTURES}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def as_vector(scores,keys):
    return np.asarray([np.nan if scores[k] is None else scores[k] for k in keys])


def finite_summary(values):
    values=np.asarray(values)
    good=values[np.isfinite(values)]
    return (float(good.mean()) if len(good) else None,
            float(good.std(ddof=1)) if len(good)>1 else None,len(good))


def table(lines,columns,rows):
    lines.extend(["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
    lines.append("")


def stage1_dump():
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ("comparison.csv","stratified_recall.csv","stratified_objects.csv","per_flyby.csv","test_overlays.png"):
        shutil.copyfile(s1.OUT/name,OUT/f"stage1_{name}")
    report=(s1.OUT/"report.md").read_text(encoding="utf-8")
    (OUT/"stage1_report.md").write_text(report.replace("(test_overlays.png)","(stage1_test_overlays.png)"),encoding="utf-8")
    baselines=OUT/"track1a"
    if not (baselines/"zero_shot.json").exists():
        return
    lines=["# Stage 1 and Track 1A schedule diagnostic","",
           "The original Stage 1 tables, paired intervals, and stratified breakdown are in [stage1_report.md](stage1_report.md).",
           "", "## Epoch-zero and 60-epoch warm start", "",
           "Both use the fixed PJ33/PJ34 test set and identical paired RGB stretch. Zero-shot confidence was selected on PJ31. The 60-epoch runs used five epochs of linear warmup followed by cosine decay, and exact checkpoint replay.", ""]
    headers=("Variant","AP@50","AP@50:95","F1","Precision","Recall","FP/window")
    use=("ap50","ap50_95","f1","precision","recall","fp_window")
    zero=load(baselines/"zero_shot.json")
    records=[("Epoch zero RGB",*[fmt(zero["test"][k]) for k in use])]
    all_rows=[dict(variant="zero_shot",seed=None,**zero["test"])]
    for variant in ARMS:
        runs=[baselines/"fixed"/variant/f"seed_{seed}"/"result.json" for seed in range(3)]
        if not all(p.is_file() for p in runs):
            continue
        tests=[load(run)["test"] for run in runs]
        all_rows.extend(dict(variant=variant,seed=seed,**test) for seed,test in enumerate(tests))
        records.append((variant,*[" ± ".join(map(fmt,finite_summary([t[k] for t in tests])[:2])) for k in use]))
    table(lines,headers,records)
    gradients=[]
    for arm in ("B","C"):
        for seed in range(3):
            path=baselines/"fixed"/arm/f"seed_{seed}"/"first_step_gradients.json"
            if path.exists():
                gradients.append((arm,seed,", ".join(fmt(x) for x in load(path)["extra_channel_l2"])))
    if gradients:
        table(lines,("Variant","Seed","Extra-channel gradient L2"),gradients)
    (OUT/"track1a_diagnostic.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    dump_csv(OUT/"track1a_diagnostic.csv",all_rows)


def collect(arch,rows,folds):
    entries={}
    for fold in folds:
        for arm in ARMS:
            for seed in range(3):
                here=OUT/arch/fold/arm/f"seed_{seed}"
                result=load(here/"result.json")
                assert result["epochs"]==80 and result["replay_exact"] and result["step_zero_exact"]
                assert min(result["gradient_norms"])>0 if arm!="A" else not result["gradient_norms"]
                with (here/"best.pt").open("rb") as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==result["best_sha256"]
                entries[fold,arm,seed]=result
    data={}
    for arm in ARMS:
        for seed in range(3):
            ordered=[]; preds=[]; cuts=[]
            for fold in folds:
                result=entries[fold,arm,seed]
                sample=[rows[ident] for ident in result["test_ids"]]
                assert len(sample)==result["test"]["ellipse"]["windows"]
                for kind in KINDS:
                    assert Ranked(sample,result["predictions"],result["threshold"],kind).metrics()==result["test"][kind]
                ordered+=sample
                preds+=result["predictions"]
                cuts += [result["threshold"]]*len(sample)
            assert len({r["id"] for r in ordered})==81
            assert sum(len(r["objects"]) for r in ordered)==72
            data[arm,seed]=ordered,preds,cuts
    return entries,data


def aggregate(arch,data,draws,seed_draws):
    comparison=[]; per_flyby=[]; per_seed=[]
    for kind in KINDS:
        keys=DETECTION+(GEOMETRY if kind=="ellipse" else ())
        ranked={k:Ranked(*v,kind) for k,v in data.items()}
        flybys=ranked["A",0].flybys
        original={arm:np.stack([as_vector(ranked[arm,seed].metrics(),keys) for seed in range(3)]) for arm in ARMS}
        for (arm,seed),rank in ranked.items():
            per_seed.append(dict(architecture=arch,kind=kind,variant=arm,seed=seed,
                                 **{k:rank.metrics().get(k) for k in DETECTION+GEOMETRY}))
        delta={arm:[] for arm in ARMS[1:]}
        cache={}
        for draw,seed_counts in zip(draws,seed_draws,strict=True):
            lookup=tuple(draw)
            if lookup not in cache:
                cache[lookup]={arm:np.stack([as_vector(ranked[arm,s].metrics(draw),keys) for s in range(3)]) for arm in ARMS}
            for arm in ARMS[1:]:
                pair=cache[lookup][arm]-cache[lookup]["A"]
                use=np.isfinite(pair)
                denominator=seed_counts@use
                values=seed_counts@np.nan_to_num(pair)
                delta[arm].append(np.divide(values,denominator,out=np.full_like(values,np.nan),where=denominator>0))
        for arm in ARMS:
            for i,metric in enumerate(keys):
                mean,std,n=finite_summary(original[arm][:,i])
                if arm=="A":
                    paired=low=high=None
                    valid_pairs=valid_draws=0
                else:
                    paired,_,valid_pairs=finite_summary(original[arm][:,i]-original["A"][:,i])
                    samples=np.asarray(delta[arm])[:,i]
                    samples=samples[np.isfinite(samples)]
                    valid_draws=len(samples)
                    low,high=map(float,np.quantile(samples,[.025,.975])) if len(samples) else (None,None)
                comparison.append(dict(architecture=arch,kind=kind,variant=arm,metric=metric,mean=mean,std=std,
                                       seeds=n,paired_delta=paired,ci_low=low,ci_high=high,
                                       paired_seeds=valid_pairs,bootstrap_draws_available=valid_draws))
        for i,flyby in enumerate(flybys):
            counts=np.eye(len(flybys),dtype=int)[i]
            ref=ranked["A",0]
            vals={arm:np.stack([as_vector(ranked[arm,s].metrics(counts),keys) for s in range(3)]) for arm in ARMS}
            for arm in ARMS:
                for j,metric in enumerate(keys):
                    mean,std,n=finite_summary(vals[arm][:,j])
                    paired,_,_=finite_summary(vals[arm][:,j]-vals["A"][:,j])
                    per_flyby.append(dict(architecture=arch,kind=kind,variant=arm,flyby=flyby,
                        windows=int(counts@ref.windows),objects=int(counts@ref.truth),metric=metric,
                        mean=mean,std=std,seeds=n,paired_delta=paired if arm!="A" else None))
    return comparison,per_flyby,per_seed


def stratified(entries,rows,properties,folds):
    object_rows=[]; strata=[]; summary=[]
    for fold in folds:
        train_ids=load(OUT/f"{fold}_preprocessing.json")["training_ids"]
        calibration=[m for ident in train_ids for m in properties[ident]]
        area_cuts=np.quantile([m[3] for m in calibration],[1/3,2/3])
        rgb_cut=np.median([m[2] for m in calibration if m[2] is not None])
        for arch in ARCHITECTURES:
            for arm in ARMS:
                for seed in range(3):
                    run=entries[arch][fold,arm,seed]
                    for ident,prediction in zip(run["test_ids"],run["predictions"],strict=True):
                        row=rows[ident]
                        kept=[p for p in prediction if p["score"]>=run["threshold"]]
                        _,_,box_index,_=match(row,kept,"box")
                        _,_,ellipse_index,geo=match(row,kept,"ellipse")
                        metrics={i:geo[j] for j,i in enumerate(ellipse_index) if i>=0}
                        for i,(coverage,ch4,rgb,area) in enumerate(properties[ident]):
                            size=("Small","Medium","Large")[np.searchsorted(area_cuts,area)]
                            con=("Unavailable" if rgb is None else "Low RGB contrast" if rgb<=rgb_cut
                                 else "Bright CH4" if ch4>0 else "Dark CH4")
                            cov="<30%" if coverage<.3 else "30–70%" if coverage<=.7 else ">70%"
                            measured=metrics.get(i,[None]*5)
                            basics=dict(architecture=arch,variant=arm,seed=seed,fold=fold,window=ident,object_index=i,
                                        box_detected=bool(i in box_index),ellipse_detected=bool(i in ellipse_index),
                                        **dict(zip(GEOMETRY,measured)))
                            object_rows.append(dict(**basics,coverage=coverage,contrast_ch4=ch4,contrast_rgb=rgb,area=area,
                                                    size_group=size,contrast_group=con,coverage_group=cov))
                            strata.extend((arch,arm,seed,dim,value,basics) for dim,value in
                                          (("coverage",cov),("contrast",con),("size",size)))
    grouped=defaultdict(list)
    for arch,arm,seed,dim,bucket,records in strata:
        grouped[arch,arm,dim,bucket,seed].append(records)
    bins={"coverage":("<30%","30–70%",">70%"),
          "contrast":("Bright CH4","Dark CH4","Low RGB contrast","Unavailable"),
          "size":("Small","Medium","Large")}
    for arch in ARCHITECTURES:
        for arm in ARMS:
            for dim,groups in bins.items():
                for group in groups:
                    per_seed=[grouped[arch,arm,dim,group,seed] for seed in range(3)]
                    for metric in ("box_recall","ellipse_recall",*GEOMETRY):
                        field={"box_recall":"box_detected","ellipse_recall":"ellipse_detected"}.get(metric,metric)
                        scores=[]; support=[]
                        for samples in per_seed:
                            valid=[r[field] for r in samples if r[field] is not None]
                            scores.append(np.mean(valid) if valid else np.nan)
                            support.append(len(valid))
                        mean,std,n=finite_summary(scores)
                        summary.append(dict(architecture=arch,variant=arm,dimension=dim,group=group,objects=len(per_seed[0]),
                                            metric=metric,mean=mean,std=std,seeds=n,
                                            measurements_seed0=support[0],measurements_seed1=support[1],
                                            measurements_seed2=support[2]))
    dump_csv(OUT/"stratified_objects.csv",object_rows)
    dump_csv(OUT/"stratified_metrics.csv",summary)
    return summary


def gallery(entries,rows,arrays,folds):
    figure,axes=plt.subplots(8,5,figsize=(17,24),layout="constrained")
    chosen=[]; seen=set()
    for arch in ARCHITECTURES:
        mapping=entries[arch]
        best=max(ARMS[1:],key=lambda arm:np.mean([mapping[f,arm,s]["validation_ellipse_ap50"] for f in folds for s in range(3)]))
        cases=[]
        for fold in folds:
            for seed in range(3):
                results=[mapping[fold,v,seed] for v in ("A",best)]
                for index,ident in enumerate(results[0]["test_ids"]):
                    filtered=[[p for p in run["predictions"][index] if p["score"]>=run["threshold"]] for run in results]
                    found=[{int(i) for i in match(rows[ident],p,"ellipse")[2] if i>=0} for p in filtered]
                    a,m=found
                    cases.append(dict(architecture=arch,fold=fold,variant=best,seed=seed,id=ident,
                        recovered=len(m-a),lost=len(a-m),delta_fp=(len(filtered[1])-len(m))-(len(filtered[0])-len(a)),
                        predictions=filtered))
        win=lambda c:(c["recovered"]-c["lost"],-c["delta_fp"],c["recovered"],-c["seed"])
        for index in range(4):
            remaining=[c for c in cases if c["id"] not in seen]
            case=(min if index==3 else max)(remaining,key=win)
            seen.add(case["id"])
            row=rows[case["id"]]
            source,valid,_=arrays[row["id"]]
            rgb=np.log1p(source[1:]).transpose(1,2,0)
            lo,hi=np.quantile(rgb[valid],[.02,.98],axis=0)
            rgb=np.clip((rgb-lo)/np.maximum(.01,hi-lo),0,1)
            rgb[~valid]=0
            stack=axes[len(chosen)]
            for j,ax in enumerate(stack):
                ax.set_axis_off()
                if j!=1:
                    ax.imshow(rgb)
            stack[0].set_title(f'{arch} · PJ{row["orbit"]} · {row["id"]}')
            trend = f'Failure: {case["lost"]} lost' if index==3 else f'Recovery: {case["recovered"]} gained'
            stack[0].set_xlabel(trend)
            stack[0].text(.025,.025,trend,transform=stack[0].transAxes,color="white",fontsize=9,
                          bbox=dict(facecolor="#ae342f" if index==3 else "#205c40",edgecolor="none",alpha=.92,pad=3))
            stack[1].imshow(np.ma.masked_where(~valid,source[0]),cmap="gray",
                            vmin=np.quantile(source[0,valid],.02),vmax=np.quantile(source[0,valid],.98))
            for j,title in enumerate(("Measured CH₄","Ground truth","A · RGB",f"{best} · methane"),1):
                stack[j].set_title(title)
            for obj in row["objects"]:
                stack[2].add_patch(Polygon(polygon(ellipse_values(obj)),fill=False,edgecolor="#45efad",lw=1.5))
            for j,predictions in enumerate(case["predictions"],3):
                for pred in predictions:
                    stack[j].add_patch(Polygon(polygon(pred["ellipse"]),fill=False,edgecolor=("#50c8ff" if j==3 else "#ffc66d"),lw=1.3))
            chosen.append({k:v for k,v in case.items() if k!="predictions"})
    figure.suptitle("Experiment 2 Stage 2 · Oriented vortex predictions",fontsize=19)
    figure.savefig(OUT/"test_overlays.png",dpi=180)
    plt.close(figure)
    dump_csv(OUT/"overlay_examples.csv",chosen)
    return chosen


def write_report(comparison,flybys,strata,chosen):
    lines=["# JOVIS Experiment 2 · Stage 2","",
           "**72 runs completed.** ResNet34-FPN and ConvNeXt-Tiny-FPN, variants A–C, four flyby-disjoint folds, seeds 0–2.",
           "", "The December 10 Experiment 4 checkpoints overlap at least one test flyby in every grouped fold. D is evaluated separately in the [fixed PJ33/PJ34 A to D comparison](fixed_gap/report.md).",
           "", "See the [Stage 1 record](stage1_report.md), [paired Stage 1 deltas](stage1_comparison.csv), [Stage 1 strata](stage1_stratified_recall.csv) and [60-epoch diagnostic](track1a_diagnostic.md).",
           "", "## Pooled out-of-fold results", "",
           "Each seed pools 81 test windows and 72 labeled vortices. Entries show mean ± sample SD across seeds. B/C paired deltas and 95% percentile intervals use 2,000 paired flyby-and-seed bootstrap draws. Geometry is conditional on one-to-one ellipse IoU ≥ 0.50 matches at the locked confidence cut. Missing geometry is omitted from paired draws and counted in the CSV.",
           ""]
    for kind,keys in (("box",DETECTION),("ellipse",DETECTION),("ellipse",GEOMETRY)):
        lines.extend([f'### {kind.title()} '+("geometry" if keys==GEOMETRY else "detection"),""])
        display=[]
        for arch in ARCHITECTURES:
            for variant in ARMS:
                subset={(r["metric"]):r for r in comparison if (r["architecture"],r["kind"],r["variant"])==(arch,kind,variant)}
                cells=[]
                for key in keys:
                    r=subset[key]
                    text=f'{fmt(r["mean"])} ± {fmt(r["std"])}'
                    if variant!="A" and r["paired_delta"] is not None:
                        text+=f' <br>Δ {r["paired_delta"]:+.4f} [{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}]'
                    cells.append(text)
                display.append((arch,variant,*cells))
        table(lines,("Architecture","Variant",*[NAMES[key] for key in keys]),display)
    lines.extend(["## Per-flyby AP@50","","Full per-flyby results are in [per_flyby.csv](per_flyby.csv).",""])
    for arch in ARCHITECTURES:
        for kind in KINDS:
            subset=[r for r in flybys if r["architecture"]==arch and r["kind"]==kind and r["metric"]=="ap50"]
            lines.extend([f"### {arch} · {kind}",""])
            table(lines,("Flyby","Windows","Vortices","A","B","C"),
              [(f"PJ{orbit}",group[0]["windows"],group[0]["objects"],
                *[f'{fmt(r["mean"])} ± {fmt(r["std"])}' for r in group])
               for orbit in sorted({r["flyby"] for r in subset})
               for group in [[r for r in subset if r["flyby"]==orbit]]])
    lines.extend(["## Strata","",
                  "Contrast uses valid methane core-minus-ring medians. Low RGB contrast is determined with each training fold's median core–ring RGB contrast. Size uses training-fold area tertiles. The two lower methane-coverage groups contain zero scored vortices. Detailed [stratified recall and matched geometry](stratified_metrics.csv) and [object records](stratified_objects.csv) accompany the report.",""])
    for arch in ARCHITECTURES:
        subset=[r for r in strata if r["architecture"]==arch and r["metric"]=="ellipse_recall" and r["group"]!="Unavailable"]
        lines.extend([f"### {arch} · ellipse recall",""])
        table(lines,("Dimension","Group","Vortices","A","B","C"),
            [(dim,group,items[0]["objects"],*[fmt(r["mean"]) for r in items])
             for dim,group in dict.fromkeys((r["dimension"],r["group"]) for r in subset)
             for items in [[r for r in subset if (r["dimension"],r["group"])==(dim,group)]]])
    lines.extend(["## Training and evaluation audit","",
                  "Both models use ImageNet-1K weights, 256×256 inputs, and matched A–C features. RGB uses the Stage 1 train-only rendering followed by fixed ImageNet mean and standard deviation. Methane normalization and the RGB-angle regression are fit using each training fold only. Methane and masks use nearest-neighbor resizing. Train augmentation applies independent horizontal and vertical flips plus mild RGB-only brightness/contrast jitter.",
                  "",
                  "The expanded stem applies the original RGB convolution and a separate zero-initialized convolution of the methane weights before summation. The two convolutions preserve the RGB kernel shape. All B/C runs asserted exact step-zero equality on a validation batch and a strictly positive first-backward gradient norm for every added input channel.",
                  "",
                  "Training uses scored pixels for BCE, Dice and center focal losses. Inference partitions score-masked foreground components by center peaks and fits ellipses to the component partitions. It rejects fitted centers outside the score mask. The full fitted ellipse and full partition box are used for matching. Ellipse IoU uses 96-point convex polygons. Orientation differences wrap modulo 180°. Each epoch is scored on validation ellipse AP@50 to select the checkpoint, then validation ellipse F1 selects the confidence cut. Box and ellipse metrics use the same locked cut.",
                  "",
                  "The optimizer used batch 8, 80 epochs, AdamW, backbone LR 1e-4 and head LR 5e-4, five warmup epochs and cosine decay. All 72 checkpoint replays reproduced exact decoded predictions. Checkpoint SHA-256 values and test metrics were verified against saved results during aggregation.",
                  "", "## Presentation gallery","",
                  "The methane arm is chosen separately for each architecture by mean validation ellipse AP@50. The eight distinct test cases illustrate recovery, false-positive changes, and two failure cases.",
                  "", "![Side-by-side test overlays](test_overlays.png)", ""])
    table(lines,("Architecture","Window","Variant","Seed","Recovered","Lost","Δ FP"),
          [(r["architecture"],r["id"],r["variant"],r["seed"],r["recovered"],r["lost"],r["delta_fp"]) for r in chosen])
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    stage1_dump()
    rows={r["id"]:r for r in s1.scene_records(s1.FIXED)}
    folds=[p.name for p in sorted((s1.DATA/"paired_flyby_folds").glob("fold_*"))]
    entries={}; comparison=[]; flybys=[]; seeds=[]
    rng=np.random.default_rng(20261211)
    draws=rng.multinomial(9,[1/9]*9,size=2000)
    seed_draws=rng.multinomial(3,[1/3]*3,size=2000)
    for arch in ARCHITECTURES:
        entries[arch],data=collect(arch,rows,folds)
        c,f,s=aggregate(arch,data,draws,seed_draws)
        comparison.extend(c); flybys.extend(f); seeds.extend(s)
    dump_csv(OUT/"comparison.csv",comparison)
    dump_csv(OUT/"per_flyby.csv",flybys)
    dump_csv(OUT/"per_seed.csv",seeds)
    arrays=s1.read_arrays(list(rows.values()))
    properties={key:measurements(r,arrays[key]) for key,r in rows.items()}
    strata=stratified(entries,rows,properties,folds)
    chosen=gallery(entries,rows,arrays,folds)
    write_report(comparison,flybys,strata,chosen)
    print("Stage 2 report and artifacts complete",flush=True)


if __name__=="__main__":
    import sys
    if "--stage1-only" in sys.argv:
        stage1_dump()
    else:
        main()


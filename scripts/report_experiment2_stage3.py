"""Aggregate Stage 3 seeds with flyby-cluster inference and final overlays."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

import run_experiment2_stage1 as s1
from pretrain_experiment2_stage3_rgb import OUT
from report_experiment2_stage2 import NAMES,fmt,table
from run_experiment2_stage3 import FOLDS
from score_experiment2_stage2 import DETECTION,GEOMETRY,Ranked,ellipse_values,match,polygon

ARMS=("RGB","early","gated","missing","refiner_rgb","refiner_gated")
SEEDS=range(5)
SOURCES=["box","ellipse"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(rows):
    runs={}
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ARMS:
                folder=OUT/("refiner" if arm.startswith("refiner") else "detector")/fold.name/("gated" if arm=="missing" else arm)/f"seed_{seed}"
                path=folder/("missing.json" if arm=="missing" else "result.json")
                entry=read(path)
                assert entry["replay_exact"] and entry["arm"]==arm and entry["seed"]==seed
                assert entry["test_ids"]==[r["id"] for r in s1.scene_records(fold) if r["split"]=="test"]
                if arm!="missing":
                    with (folder/"best.pt").open("rb") as file:
                        assert hashlib.file_digest(file,"sha256").hexdigest()==entry["best_sha256"]
                for kind in SOURCES:
                    actual=Ranked([rows[i] for i in entry["test_ids"]],entry["predictions"],entry["threshold"],kind).metrics()
                    assert actual==entry["test"][kind]
                runs[fold.name,seed,arm]=entry
    return runs


def datum(runs,rows,seed,arm):
    items=[]; predictions=[]; cuts=[]
    for f in FOLDS:
        run=runs[f.name,seed,arm]
        items.extend(rows[i] for i in run["test_ids"])
        predictions.extend(run["predictions"])
        cuts.extend([run["threshold"]]*len(run["test_ids"]))
    assert len({r["id"] for r in items})==81 and sum(len(r["objects"]) for r in items)==72
    return items,predictions,cuts


def numbers(rank,keys,counts=None):
    v=rank.metrics(counts)
    return np.array([v[k] if v[k] is not None else np.nan for k in keys])


def finite(x):
    return x[np.isfinite(x)]


def mean(x):
    valid=finite(np.asarray(x))
    return float(valid.mean()) if valid.size else None


def sd(x):
    valid=finite(np.asarray(x))
    return float(valid.std(ddof=1)) if valid.size>1 else None


class StableRank(Ranked):
    def __init__(self, rows, predictions, cuts, kind):
        super().__init__(rows,predictions,cuts,kind)
        items=[(p["score"],window,local) for window,ps in enumerate(predictions)
               for local,p in enumerate(sorted(ps,key=lambda p:-p["score"]))]
        items.sort(key=lambda i:-i[0])
        assert np.array_equal(self.scores,np.asarray([x[0] for x in items]))
        self.window_order=np.asarray([x[1] for x in items],dtype=int)
        self.local_order=np.asarray([x[2] for x in items],dtype=int)


class PermutedRank(Ranked):
    """Reuse per-window match assignments while swapping whole flyby clusters."""
    def __init__(self,a,b,sign):
        self.flybys=a.flybys
        self.truth=a.truth
        self.windows=a.windows
        self.kind=a.kind
        picka=~sign[a.cluster]
        pickb=sign[b.cluster]
        scores=np.r_[a.scores[picka],b.scores[pickb]]
        windows=np.r_[a.window_order[picka],b.window_order[pickb]]
        local=np.r_[a.local_order[picka],b.local_order[pickb]]
        order=np.lexsort((local,windows,-scores))
        self.scores=scores[order]
        self.cluster=np.r_[a.cluster[picka],b.cluster[pickb]][order]
        self.cuts=np.r_[a.cuts[picka],b.cuts[pickb]][order]
        self.hits=np.r_[a.hits[picka],b.hits[pickb]][order]
        self.geometry=np.r_[a.geometry[picka],b.geometry[pickb]][order]


def summary(data,save=True,master_name="master_stage3.csv"):
    summary_rows=[]; per_flyby=[]; per_seed=[]
    rng=np.random.default_rng(20261211)
    draws=rng.multinomial(9,[1/9]*9,size=2000)
    seed_draws=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(draws))
    signs=np.array(list(itertools.product((False,True),repeat=9)),dtype=bool)
    for kind in SOURCES:
        keys=DETECTION+(GEOMETRY if kind=="ellipse" else ())
        ranked={(arm,seed):StableRank(*v,kind) for (arm,seed),v in data.items()}
        nominal={arm:np.stack([numbers(ranked[arm,seed],keys) for seed in SEEDS]) for arm in ARMS}
        ref=ranked["RGB",0]
        for arm in ARMS:
            for seed in SEEDS:
                stats=ranked[arm,seed].metrics()
                per_seed.append(dict(arm=arm,seed=seed,kind=kind,**{k:stats.get(k) for k in DETECTION+GEOMETRY}))
        boots={arm:[] for arm in ARMS if arm!="RGB"}
        extra={arm:[] for arm in ("refiner_rgb","refiner_gated") if arm in ARMS}
        for draw,seed_counts in zip(draws,seed_draws,strict=True):
            scores={arm:np.stack([numbers(ranked[arm,seed],keys,draw) for seed in SEEDS]) for arm in ARMS}
            for arms,base in ((boots,"RGB"),(extra,"gated")):
                for arm in arms:
                    delta=scores[arm]-scores[base]
                    good=np.isfinite(delta)
                    bottom=seed_counts@good
                    top=seed_counts@np.nan_to_num(delta)
                    arms[arm].append(np.divide(top,bottom,out=np.full_like(top,np.nan),where=bottom>0))
        for arm in ARMS:
            base=nominal["RGB"]
            p_values=[None]*len(keys)
            if arm!="RGB":
                actual=nominal[arm]-base
                permuted_values=[]
                for sign in signs:
                    diffs=np.stack([numbers(PermutedRank(ranked["RGB",s],ranked[arm,s],~sign),keys)-
                                    numbers(PermutedRank(ranked["RGB",s],ranked[arm,s],sign),keys)
                                    for s in SEEDS])
                    permuted_values.append([mean(diffs[:,j]) for j in range(len(keys))])
                for j,column in enumerate(np.array(permuted_values,dtype=float).T):
                    observed=mean(actual[:,j])
                    good=finite(column)
                    if len(good) and observed is not None:
                        p_values[j]=float(np.mean(np.abs(good)>=abs(observed)-1e-12))
            for j,key in enumerate(keys):
                pair=base_delta=low=high=ref_low=ref_high=None
                n_boot=0
                if arm in boots:
                    pair=mean(nominal[arm][:,j]-base[:,j])
                    b=finite(np.asarray(boots[arm])[:,j])
                    n_boot=len(b)
                    if len(b):
                        low,high=map(float,np.quantile(b,[.025,.975]))
                if arm in extra:
                    base_delta=mean(nominal[arm][:,j]-nominal["gated"][:,j])
                    e=finite(np.asarray(extra[arm])[:,j])
                    if len(e):
                        ref_low,ref_high=map(float,np.quantile(e,[.025,.975]))
                summary_rows.append(dict(arm=arm,kind=kind,metric=key,mean=mean(nominal[arm][:,j]),std=sd(nominal[arm][:,j]),
                    delta_vs_rgb=pair,ci_low=low,ci_high=high,paired_permutation_p=p_values[j],valid_bootstraps=n_boot,
                    delta_vs_unrefined_gated=base_delta,refiner_ci_low=ref_low,refiner_ci_high=ref_high))
        for group,flyby in enumerate(ref.flybys):
            counts=np.eye(len(ref.flybys),dtype=int)[group]
            for arm in ARMS:
                values=np.stack([numbers(ranked[arm,s],keys,counts) for s in SEEDS])
                for j,key in enumerate(keys):
                    per_flyby.append(dict(flyby=flyby,arm=arm,kind=kind,metric=key,windows=int(ref.windows[group]),
                        objects=int(ref.truth[group]),mean=mean(values[:,j]),std=sd(values[:,j])))
    if save:
        dump(OUT/master_name,summary_rows)
        dump(OUT/"per_flyby.csv",per_flyby)
        dump(OUT/"per_seed.csv",per_seed)
    return summary_rows,per_flyby


def strata(runs,rows,phenotypes=None):
    if phenotypes is None:
        phenotypes=OUT/"phenotyping/vortex_phenotypes_table.csv"
    with phenotypes.open(newline="",encoding="utf-8") as file:
        features={(r["window"],int(r["object_index"])):r for r in csv.DictReader(file)}
    arrays=s1.read_arrays(list(rows.values()))
    from report_experiment2_stage1 import measurements
    sizes={}
    contrasts={}
    for fold in FOLDS:
        calibrate=[r for r in s1.scene_records(fold) if r["split"]=="train"]
        raw=[m for r in calibrate for m in measurements(r,arrays[r["id"]])]
        sizes[fold.name]=np.quantile([m[3] for m in raw],[1/3,2/3])
        contrasts[fold.name]=float(np.median([m[2] for m in raw if m[2] is not None]))
    values={}
    objects=[]
    for (fold,seed,arm),run in runs.items():
        for ident,prediction in zip(run["test_ids"],run["predictions"],strict=True):
            row=rows[ident]
            eligible=[p for p in prediction if p["score"]>=run["threshold"]]
            _,_,bx,_=match(row,eligible,"box")
            _,_,el,geo=match(row,eligible,"ellipse")
            errs={int(index):result for index,result in zip(el,geo,strict=True) if index>=0}
            for i,visible in enumerate(measurements(row,arrays[ident])):
                feature=features[ident,i]
                ch4=float(feature["methane_contrast"])
                kind="Bright" if ch4>=1 else "Dark" if ch4<=-1 else "Neutral"
                rgb="Low RGB contrast" if visible[2]<=contrasts[fold] else "High RGB contrast"
                size=("Small","Medium","Large")[np.searchsorted(sizes[fold],visible[3])]
                rowout=dict(fold=fold,seed=seed,arm=arm,id=ident,index=i,methane_contrast=kind,visible_contrast=rgb,
                    size=size,box_recall=bool(i in bx),ellipse_recall=bool(i in el),**dict(zip(GEOMETRY,errs.get(i,[None]*5))))
                objects.append(rowout)
                for dimension,label in (("methane_contrast",kind),("visible_contrast",rgb),("size",size)):
                    values.setdefault((arm,dimension,label,seed),[]).append(rowout)
    summaries=[]
    for arm,dim,label in sorted({k[:3] for k in values}):
        cases=[values[arm,dim,label,seed] for seed in SEEDS]
        for metric in ("box_recall","ellipse_recall",*GEOMETRY):
            counts=[sum(r[metric] is not None for r in case) for case in cases]
            vals=[mean(np.asarray([r[metric] for r in case if r[metric] is not None],dtype=float)) for case in cases]
            vs=np.asarray(vals,dtype=float)
            summaries.append(dict(arm=arm,dimension=dim,group=label,objects=len(cases[0]),metric=metric,
                                  mean=mean(vs),std=sd(vs),matches_or_objects_per_seed=";".join(map(str,counts))))
    dump(OUT/"stratified_metrics.csv",summaries)
    dump(OUT/"stratified_objects.csv",objects)
    return summaries


def gallery(runs,rows):
    arrays=s1.read_arrays(list(rows.values()))
    angle=read(s1.OUT/"angles.json")
    cases=[]
    for fold in FOLDS:
        for seed in SEEDS:
            group=[runs[fold.name,seed,arm] for arm in ("RGB","gated","refiner_gated")]
            for index,ident in enumerate(group[0]["test_ids"]):
                matches=[]; predictions=[]
                for run in group:
                    prediction=[p for p in run["predictions"][index] if p["score"]>=run["threshold"]]
                    _,_,hits,metrics=match(rows[ident],prediction,"ellipse")
                    matches.append({int(i):float(g[0]) for i,g in zip(hits,metrics,strict=True) if i>=0})
                    predictions.append(prediction)
                a,g,r=matches
                scores=(len(g)-len(a),len(r)-len(g),sum(r.values())-sum(g.values()),len(r)-len(a))
                shared=set(a)&set(g)
                methane_localization=sum(g[i]-a[i] for i in shared)
                methane_fp_delta=(len(predictions[1])-len(g))-(len(predictions[0])-len(a))
                cases.append(dict(fold=fold.name,seed=seed,id=ident,arm3_delta=scores[0],refiner_delta=scores[1],
                                  refiner_iou_sum_delta=scores[2],combined_delta=scores[3],
                                  arm3_matched_iou_delta=methane_localization,arm3_fp_delta=methane_fp_delta,
                                  prediction=predictions))
    seen=set(); selected=[]
    choices=(
        ("Methane recovery",lambda c:c["arm3_delta"]>0 and c["combined_delta"]>0,
         lambda c:(c["arm3_delta"],c["combined_delta"]),1),
        ("Methane localization",lambda c:c["arm3_delta"]==0 and c["arm3_matched_iou_delta"]>0 and c["combined_delta"]>=0,
         lambda c:c["arm3_matched_iou_delta"],2),
        ("Ellipse refinement",lambda c:c["refiner_delta"]>0,
         lambda c:(c["refiner_delta"],c["refiner_iou_sum_delta"]),3),
        ("Failure case",lambda c:c["combined_delta"]<0,
         lambda c:(-c["combined_delta"],len(c["prediction"][2])),2),
    )
    for category,predicate,key,count in choices:
        for _ in range(count):
            options=[c for c in cases if c["id"] not in seen and predicate(c)]
            if not options:
                break
            selected_case=max(options,key=key)
            seen.add(selected_case["id"])
            selected.append(dict(selected_case,category=category))
    assert 6<=len(selected)<=9
    fig,axes=plt.subplots(len(selected),6,figsize=(17,21),layout="constrained")
    for panels,case in zip(axes,selected,strict=True):
        ident=case["id"]
        raw,valid,_=arrays[ident]
        rgb=np.log1p(raw[1:]).transpose(1,2,0)
        low,high=np.quantile(rgb[valid],[.02,.98],axis=0)
        rgb=np.clip((rgb-low)/np.maximum(.01,high-low),0,1)*valid[:,:,None]
        stats=read(OUT/f'{case["fold"]}_preprocessing.json')
        features=s1.preprocess(rows[ident],arrays,angle,stats,128)[0]
        residual=features[5]*stats["residual_std"]
        for i,ax in enumerate(panels):
            ax.set_axis_off()
            if i==1:
                ax.imshow(np.ma.masked_where(~valid,raw[0]),cmap="gray")
            elif i==2:
                ax.imshow(np.ma.masked_where(~valid,residual),cmap="RdBu_r",vmin=-90,vmax=90)
            else:
                ax.imshow(rgb)
        for ax,title in zip(panels,(f'{case["category"]} · PJ{rows[ident]["orbit"]} · {ident}',"Measured CH₄","CH₄ residual",
                                  "Ground truth","Arm 1 · RGB","Arm 3 · CH₄ + refiner"),strict=True):
            ax.set_title(title,fontsize=9)
        for obj in rows[ident]["objects"]:
            panels[3].add_patch(Polygon(polygon(ellipse_values(obj)),fill=False,edgecolor="#36efad",lw=1.3))
        for ax,predictions,color in ((panels[4],case["prediction"][0],"#55ddff"),(panels[5],case["prediction"][2],"#ffba61")):
            for p in predictions:
                ax.add_patch(Polygon(polygon(p["ellipse"]),fill=False,edgecolor=color,lw=1.3))
    fig.savefig(OUT/"final_presentation_overlays.png",dpi=180)
    plt.close(fig)
    dump(OUT/"gallery_examples.csv",[{k:v for k,v in c.items() if k!="prediction"} for c in selected])


def report(summary_rows,flybys,strata_rows,runs):
    zero=read(OUT/"pretrain_rgb_15flyby/zero_shot_transfer.json")
    ph=read(OUT/"phenotyping/statistics.json")
    first_three=sum(run["best_epochs"]==[1,2,3] for (_,_,arm),run in runs.items() if arm in ("RGB","early","gated"))
    ssl=[read(OUT/"methane_ssl"/f.name/"provenance.json") for f in FOLDS]
    lines=["# Experiment 2 Stage 3 · JOVIS-CH₄","",
        "Four grouped, flyby-disjoint folds and five seeds. Every seed pools 81 out-of-fold windows and 72 vortices. "
        "The 60 fitted detectors, 20 missing-modality replays, and 40 refinement runs passed exact checkpoint replay checks.",
        "", "## Disjoint RGB transfer", "",
        "ImageNet initialization retains the random detection head. The Jupiter-pretrained head used only RGB from outside the Experiment 2 flybys. Score cuts use the disjoint RGB training subset. Paired RGB stretches use each evaluation fold’s training windows.",""]
    table(lines,("Initialization","Box AP@50","Ellipse AP@50","Ellipse F1"),[(k,fmt(v["box"]["ap50"]),fmt(v["ellipse"]["ap50"]),fmt(v["ellipse"]["f1"])) for k,v in zero.items()])
    lines+=["## Training and evaluation protocol","",
        "Detector training uses 80 epochs, five warmup epochs, cosine decay, AdamW, EMA decay 0.99, independent H/V flips, and mild RGB jitter. "
        "Validation ellipse AP@50 ranks EMA checkpoints. Ties favor earlier epochs. The three top EMA states are averaged. "
        "A fixed grid is applied to unaugmented training predictions to select maximum ellipse F1; validation and test labels do not select the confidence threshold. "
        "The uncertainty tables use four-view probability-map TTA for every detector arm.",
        "", "In Arm 4, local methane, residual methane, and validity are all set to zero on the trained Arm 3 model. "
        "The checkpoint and locked training-derived cut remain those of Arm 3. Refiner crops use Arm 3 proposals with shared box scores and retain the original ellipse if a proposed refined center is outside the score mask.",
        "", f"Validation tied early in some folds. {first_three} of 60 fitted detectors selected epochs 1, 2, and 3. "
        "These selected checkpoints reflect early adaptation even though every detector ran its full schedule.",
        "", "## Methane SSL cohort audit",""]
    table(lines,("Fold","Flyby-excluded","Angle-excluded after flyby filter","Used","Excluded flybys"),
          [(f.name,a["flyby_excluded"],a["angle_excluded"],a["used"],", ".join(map(str,a["forbidden_flybys"]))) for f,a in zip(FOLDS,ssl,strict=True)])
    lines+=["## Main benchmarks","",
        "Values are mean ± sample SD across seeds. Δ and 95% intervals pair both flybys and seeds in 2,000 bootstrap samples. "
        "The exact paired permutation test swaps whole flybys across all paired seeds and recalculates pooled metrics for each of the 512 assignments. "
        "Matched geometry uses ellipse IoU ≥ 0.50 at the locked confidence cutoff. P-values are unadjusted.",""]
    for kind,keys in (("box",DETECTION),("ellipse",DETECTION),("ellipse",GEOMETRY)):
        lines+=[f'### {kind.title()} '+("geometry" if keys==GEOMETRY else "detection"),""]
        grid=[]
        for arm in ARMS:
            values={r["metric"]:r for r in summary_rows if r["arm"]==arm and r["kind"]==kind}
            cells=[]
            for key in keys:
                v=values[key]
                cell=f'{fmt(v["mean"])} ± {fmt(v["std"])}'
                if v["ci_low"] is not None:
                    cell+=f' <br>Δ {v["delta_vs_rgb"]:+.4f} [{v["ci_low"]:+.4f}, {v["ci_high"]:+.4f}] · p={v["paired_permutation_p"]:.4f}'
                cells.append(cell)
            grid.append([arm,*cells])
        table(lines,["Arm",*[NAMES[k] for k in keys]],grid)
    lines+=["## Paired refiner comparisons","",
            "The refiners keep Arm 3’s original box and confidence score and update its oriented ellipse. Exact box metrics are therefore unchanged relative to Arm 3.",""]
    table(lines,("Arm","Metric","Δ vs. unrefined Arm 3","95% CI"),
          [(r["arm"],NAMES[r["metric"]],fmt(r["delta_vs_unrefined_gated"]),
            f'[{fmt(r["refiner_ci_low"])}, {fmt(r["refiner_ci_high"])}]')
           for r in summary_rows if r["kind"]=="ellipse" and r["arm"].startswith("refiner")])
    lines+=["## Per-flyby ellipse AP@50",""]
    table(lines,("Flyby","Windows","Vortices",*ARMS),
          [(f"PJ{orbit}",group[0]["windows"],group[0]["objects"],
            *[f'{fmt(r["mean"])} ± {fmt(r["std"])}' for r in group])
           for orbit in sorted({r["flyby"] for r in flybys})
           for group in [[r for arm in ARMS for r in flybys if r["arm"]==arm and r["flyby"]==orbit and r["kind"]=="ellipse" and r["metric"]=="ap50"]]])
    lines+=["## Stratified ellipse recall",""]
    table(lines,("Group","Vortices",*ARMS),
          [(group,sec[0]["objects"],*[fmt(r["mean"]) for r in sec])
           for dim,group in dict.fromkeys((r["dimension"],r["group"]) for r in strata_rows)
           for sec in [[r for arm in ARMS for r in strata_rows if r["dimension"]==dim and r["group"]==group and r["arm"]==arm and r["metric"]=="ellipse_recall"]]])
    lines+=["## Vertical morphology","",
             f'RGB-only leave-one-flyby-out R² {ph["leave_one_flyby_out_r2"]:.3f}. Spearman rho {ph["spearman_rho"]:.3f}. '
             f'Within-flyby permutation p {ph["spearman_within_flyby_permutation_p"]:.4f}. '
             f'BIC selected {ph["selected_gmm_components"]} mixture components. The phenotype gallery includes {len(ph["pairs"])} visible look-alike pairs.',
             "", "[Phenotype report](phenotyping/report.md)", "", "![Final presentation overlays](final_presentation_overlays.png)",""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    rows={r["id"]:r for r in s1.scene_records(s1.FIXED)}
    runs=collect(rows)
    data={(arm,seed):datum(runs,rows,seed,arm) for arm in ARMS for seed in SEEDS}
    records,flybys=summary(data)
    strata_rows=strata(runs,rows)
    gallery(runs,rows)
    report(records,flybys,strata_rows,runs)
    print("Stage 3 master report complete",flush=True)


if __name__=="__main__":
    main()


"""Audit Stage 3B selection, activation and paired metrics."""
import numpy as np
import report_experiment2_stage3 as report
import run_experiment2_stage3b as b


def original_ties(rows):
    exact=[]
    for fold in b.old.FOLDS:
        for seed in range(5):
            path=b.PRETRAIN/"detector"/fold.name
            a=report.read(path/"RGB"/f"seed_{seed}"/"result.json")
            m=report.read(path/"gated"/f"seed_{seed}"/"result.json")
            for o in sorted({rows[i]["orbit"] for i in a["test_ids"]}):
                indices=[j for j,i in enumerate(a["test_ids"]) if rows[i]["orbit"]==o]
                exact.append(dict(fold=fold.name,seed=seed,flyby=o,windows=len(indices),
                    original_decoded_windows_identical=sum(a["predictions"][j]==m["predictions"][j] for j in indices),
                    original_best_gated_epochs="|".join(map(str,m["best_epochs"]))))
    report.dump(b.OUT/"original_prediction_tie_audit.csv",exact)


def selected(runs,rows):
    epochs=[];activation=[]; flybys=[]
    for (fold,seed,arm),r in sorted(runs.items()):
        assert min(r["best_epochs"])>=b.ELIGIBLE
        if arm in b.ARMS:
            eligible=[p for p in r["history"] if p["eligible"]]
            wanted=[p["epoch"] for p in sorted(eligible,key=lambda a:a["validation_loss"])[:3]]
            assert wanted==r["best_epochs"]
        epochs.append(dict(fold=fold,seed=seed,arm=arm,
                epochs="|".join(map(str,r["best_epochs"])),validation_loss=r.get("validation_loss","")))
        if arm not in ("gated","frozen"):
            continue
        if arm=="frozen":
            assert r["gradient_proof"]["frozen_backbone_exact_through_epoch20"]
        after=r["activation"]
        for partition,epoch,a in [("validation",s["epoch"],s["activation"]) for s in r["selected_checkpoints"]]+[("test","averaged",after)]:
            for orbit,v in a["flyby"].items():
                stats={f"{kind}_p{i+2}":x for kind,values in (
                    ("gate",v["mean_gate"]),("weight",a["proj_weight_l2"]),("bias",a["proj_bias_l2"]),("fusion_rms",v["fusion_rms"]))
                       for i,x in enumerate(values)}
                activation.append(dict(fold=fold,seed=seed,arm=arm,epoch=epoch,partition=partition,flyby=int(orbit),
                    windows=v["windows"],**stats,logit_mae=v["mean_logit_mae"],windows_changed=v["windows_changed"]))
        for orbit,values in after["flyby"].items():
            indices=[j for j,i in enumerate(r["test_ids"]) if rows[i]["orbit"]==int(orbit)]
            baseline=runs[fold,seed,"RGB"]
            assert baseline["test_ids"]==r["test_ids"]
            flybys.append(dict(fold=fold,seed=seed,arm=arm,flyby=int(orbit),windows=values["windows"],
                forward_logits_differ=values["windows_changed"],mean_logit_mae=values["mean_logit_mae"],
                decoded_windows_differ_from_rgb=sum(r["predictions"][j]!=baseline["predictions"][j] for j in indices)))
    report.dump(b.OUT/"selected_epochs.csv",epochs)
    report.dump(b.OUT/"fusion_activation.csv",activation)
    report.dump(b.OUT/"flyby_adaptation.csv",flybys)
    return epochs,activation,flybys


def metrics_tables(lines,summary,per,arms):
    for kind,keys in (("box",report.DETECTION),("ellipse",report.DETECTION),("ellipse",report.GEOMETRY)):
        lines += [f'### {kind.title()} '+("geometry" if keys==report.GEOMETRY else "detection"),""]
        render=[]
        for arm in arms:
            out=[arm]
            for metric in keys:
                r=next(r for r in summary if (r["arm"],r["kind"],r["metric"])==(arm,kind,metric))
                txt=f'{report.fmt(r["mean"])} ± {report.fmt(r["std"])}'
                if r["ci_low"] is not None:
                    txt+=f' <br>Δ {r["delta_vs_rgb"]:+.4f} [{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}] · p={r["paired_permutation_p"]:.4f}'
                out.append(txt)
            render.append(out)
        report.table(lines,("Arm",*[report.NAMES[k] for k in keys]),render)
    for kind in ("box","ellipse"):
        lines += [f"## Per-flyby {kind} AP@50",""]
        scored=[]
        for orbit in sorted({r["flyby"] for r in per}):
            cells=[r for arm in arms for r in per if (r["arm"],r["flyby"],r["kind"],r["metric"])==(arm,orbit,kind,"ap50")]
            scored.append((f"PJ{orbit}",cells[0]["windows"],cells[0]["objects"],
                           *[f'{report.fmt(c["mean"])} ± {report.fmt(c["std"])}' for c in cells]))
        report.table(lines,("Flyby","Windows","Vortices",*arms),scored)


def main():
    report.OUT=b.OUT
    report.ARMS=("RGB","early","gated","missing","frozen","refiner_rgb","refiner_gated")
    rows={r["id"]:r for r in b.s1.scene_records(b.s1.FIXED)}
    runs=report.collect(rows)
    original_ties(rows)
    epochs,act,flyby=selected(runs,rows)
    summary,per=report.summary({(arm,seed):report.datum(runs,rows,seed,arm) for arm in report.ARMS for seed in report.SEEDS})
    lines=["# Stage 3B · Continuous selection and bounded ellipse refinement","",
           "All fits used the existing disjoint Jupiter RGB checkpoint and fold-safe methane SSL encoders. "
           "Detector checkpoints are top-three EMA states selected by minimum continuous four-view validation loss at eligible epochs 10–80. "
           "Confidence cuts use unaugmented training predictions. The frozen-RGB diagnostic holds the encoder fixed through epoch 20.",
           "", "The two refiners retain Arm 3’s boxes and confidence scores. They optimize only Gaussian Hellinger/ProbIoU loss, "
           "with ±4 native-pixel center displacement bounds, ±20% bounds on each semiaxis, and a fallback for centers outside score masks.",
           "", "## Selected detector epochs", ""]
    groups=[]
    for fold in b.old.FOLDS:
        for arm in b.ARMS:
            values=[int(v) for x in epochs if x["fold"]==fold.name and x["arm"]==arm for v in x["epochs"].split("|")]
            groups.append((fold.name,arm,min(values),float(np.median(values)),max(values)))
    report.table(lines,("Fold","Arm","Minimum","Median","Maximum"),groups)
    lines+=["## Selected fusion magnitudes","",
            "Window-weighted means across five seeds for the averaged checkpoints, on the held-out fold.",""]
    scales=range(2,5)
    magnitudes=[]
    for fold in b.old.FOLDS:
        for arm in ("gated","frozen"):
            values=[a for a in act if a["fold"]==fold.name and a["arm"]==arm and a["epoch"]=="averaged"]
            weights=[v["windows"] for v in values]
            result=[f'{np.average([v[f"{quantity}_p{i}"] for v in values],weights=weights):.5f}'
                    for quantity in ("weight","gate","fusion_rms") for i in scales]
            magnitudes.append((fold.name,arm,*result))
    report.table(lines,("Fold","Arm",*[f"{q} P{i}" for q in ("Projection L2","Effective gate","Fusion RMS") for i in scales]),magnitudes)
    lines+=["## Fusion audit","",
            "Forward changes compare the same averaged model with its methane residual path on and off. "
            "Decoded changes compare its predictions with the independently fitted RGB arm. "
            "These checks measure signal use even if ranked AP ties.",""]
    for arm in ("gated","frozen"):
        table=[]
        for orbit in sorted({r["flyby"] for r in flyby}):
            x=[r for r in flyby if r["arm"]==arm and r["flyby"]==orbit]
            table.append((f"PJ{orbit}",sum(r["windows"] for r in x),sum(r["forward_logits_differ"] for r in x),
                          sum(r["decoded_windows_differ_from_rgb"] for r in x),
                          f'{sum(r["mean_logit_mae"] for r in x)/len(x):.6f}'))
        lines += [f"### {arm}",""]
        report.table(lines,("Flyby","Window-seed trials","Forward changes","Decoded changes","Mean absolute logit change"),table)
    lines+=["## Grouped results","","Mean ± sample SD across five seeds. Δ versus RGB with paired flyby-and-seed bootstrap intervals and exact paired flyby permutation p-values.",""]
    metrics_tables(lines,summary,per,report.ARMS)
    lines+=["## Bounded refinement vs. unrefined gated Arm 3",""]
    report.table(lines,("Refiner","Metric","Paired delta","95% CI"),[
        (r["arm"],report.NAMES[r["metric"]],report.fmt(r["delta_vs_unrefined_gated"]),
         f'[{report.fmt(r["refiner_ci_low"])}, {report.fmt(r["refiner_ci_high"])}]')
        for r in summary if r["kind"]=="ellipse" and r["arm"] in ("refiner_rgb","refiner_gated")])
    (b.OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Stage 3B report complete",len(runs),"exact replay records",flush=True)


if __name__=="__main__":
    main()


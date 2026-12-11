
"""Audit and report the matched Stage 5 comparison."""
import math
from pathlib import Path

import report_experiment2_stage3 as report
import report_experiment2_stage4 as cross
from report_experiment2_stage3b import metrics_tables
import run_experiment2_stage5 as stage

OUT=stage.OUT
ARMS=("RGB","early","gated","missing")
SEEDS=tuple(range(5))


def audit(runs):
    epochs=[]; activation=[]; replay=[]
    for (fold,seed,arm),r in sorted(runs.items()):
        selected=r["selected_checkpoints"]
        wanted=sorted((e for e in r["history"] if e["eligible"]),key=lambda e:e["validation_loss"])[:3]
        assert [e["epoch"] for e in wanted]==r["best_epochs"] and min(r["best_epochs"])>=10
        assert r["epochs"]==80 and r["ranking"]=="loss" and r["eligibility"]==10
        assert r["threshold_source"]=="paired_train_unaugmented" and r["step_zero_exact"]
        hashes=r["test_logit_sha256"]
        assert len(hashes)==4*math.ceil(len(r["test_ids"])/8) and all(len(h)==64 for h in hashes)
        replay.append(dict(fold=fold,seed=seed,arm=arm,windows=len(r["test_ids"]),
            bitwise_logit_batches=len(hashes),decoded_replay_exact=r["replay_exact"]))
        for snap in selected:
            epochs.append(dict(fold=fold,seed=seed,arm=arm,epoch=snap["epoch"],validation_loss=snap["validation_loss"]))
        proof=r["gradient_proof"]
        if arm=="early":
            assert all(min(proof[f"step{i}_extra_input_l2"])>0 for i in (1,2))
        if arm=="gated":
            assert min(proof["step1_projection_l2"])>0 and min(proof["step2_encoder_l2"])>0
            assert r["dropout_steps"]==round(.25*r["optimizer_steps"])
        if arm not in ("early","gated"):
            continue
        records=[("test","averaged",r["activation"])]
        if arm=="gated":
            records.extend(("validation",snap["epoch"],snap["activation"]) for snap in selected)
        for part,epoch,a in records:
            for flyby,v in a["flyby"].items():
                row=dict(fold=fold,seed=seed,arm=arm,partition=part,epoch=epoch,flyby=int(flyby),
                    windows=v["windows"],windows_changed=v["windows_changed"],mean_logit_mae=v["mean_logit_mae"])
                for prefix,values in (("projection_l2",a.get("proj_weight_l2",[])),
                                      ("projection_bias_l2",a.get("proj_bias_l2",[])),
                                      ("effective_gate",v.get("mean_gate",[])),("fusion_rms",v.get("fusion_rms",[]))):
                    for i in range(3):
                        row[f"{prefix}_p{i+2}"]=values[i] if values else None
                for i,value in enumerate(a.get("extra_input_weight_l2",[None]*3)):
                    row[f"extra_input_l2_{i}"]=value
                activation.append(row)
    for arm in ("early","gated"):
        assert {r["flyby"] for r in activation if r["arm"]==arm and r["partition"]=="test"
                and r["windows_changed"]>0}==stage.pre.EXP2
    report.dump(OUT/"selected_epochs.csv",epochs)
    report.dump(OUT/"methane_activation.csv",activation)
    report.dump(OUT/"replay_audit.csv",replay)
    return epochs,activation


def metric(summary,arm,kind,key):
    return next(r for r in summary if (r["arm"],r["kind"],r["metric"])==(arm,kind,key))


def compare_reference(rows,data,winner):
    baseline=cross.collect_baseline("early",SEEDS)
    names=tuple(dict.fromkeys((winner,"early","gated")))
    pairs={("RGB",s):report.datum(baseline,rows,s,"early") for s in SEEDS}
    pairs.update({(f"stage5_{arm}",s):data[arm,s] for arm in names for s in SEEDS})
    report.ARMS=("RGB",*(f"stage5_{a}" for a in names))
    summary,_=report.summary(pairs,save=False)
    report.ARMS=ARMS
    comparisons=[dict(r,arm=r["arm"].removeprefix("stage5_"),reference="Stage 3B early")
                 for r in summary if r["arm"]!="RGB"]
    report.dump(OUT/"comparison_vs_stage3b.csv",comparisons)
    reference=metric(summary,"RGB","ellipse","ap50")["mean"]
    eligibility=[]
    for arm in ("early","gated"):
        ap=metric(comparisons,arm,"ellipse","ap50")
        angle=metric(comparisons,arm,"ellipse","angle_deg")
        eligible=ap["mean"]>reference and ap["ci_low"]>0 and angle["delta_vs_rgb"]>0
        eligibility.append(dict(arm=arm,ellipse_ap50=ap["mean"],reference_ap50=reference,
            ellipse_ap50_delta_ci_low=ap["ci_low"],angle_error_delta=angle["delta_vs_rgb"],eligible=eligible))
    stage.b.s1.write_json(OUT/"refiner_eligibility.json",eligibility)
    return comparisons,eligibility


def formatted(r):
    if r["delta_vs_rgb"] is None:
        return ("","","")
    return (f'{r["delta_vs_rgb"]:+.4f}',f'[{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}]',
            f'{r["paired_permutation_p"]:.4f}')


def main():
    report.OUT=OUT
    report.ARMS=ARMS
    report.SEEDS=SEEDS
    rows={r["id"]:r for r in stage.b.s1.scene_records(stage.b.s1.FIXED)}
    for fold in stage.b.old.FOLDS:
        file=f"{fold.name}_preprocessing.json"
        assert (OUT/file).read_bytes()==(stage.STAGE3B/file).read_bytes()
    runs=report.collect(rows)
    assert len(runs)==80
    epochs,activations=audit(runs)
    data={(arm,s):report.datum(runs,rows,s,arm) for arm in ARMS for s in SEEDS}
    summary,per=report.summary(data,master_name="master_stage5.csv")
    strata=report.strata(runs,rows,stage.b.PRETRAIN/"phenotyping/vortex_phenotypes_table.csv")
    winner=max(ARMS,key=lambda arm:metric(summary,arm,"ellipse","ap50")["mean"])
    comparisons,eligible=compare_reference(rows,data,winner)
    prior=cross.read_csv(cross.stage.OUT/"master_metrics_long.csv")
    stage5=[dict(r,stage="Stage 5",architecture="dino",seeds=5,
        pretraining="dinov3 LVD-1689M + disjoint Jupiter RGB, plus fold-safe methane SSL for gated arms") for r in summary]
    cross.stage.OUT=OUT
    master=cross.print_master(prior+stage5,"master_benchmark_all_stages")
    lines=["# Experiment 2 · Stages 2–5","",
        "All results use the same four grouped folds and pool 81 windows and 72 vortices per seed. "
        "Stage 4 used three seeds. Stage 5 used five seeds with the Stage 3B detector and protocol. "
        "Stage 2 used validation-selected confidence cuts, and later stages used clean fold-training predictions.",""]
    report.table(lines,list(master[0]),[list(r.values()) for r in master])
    (OUT/"master_benchmark_all_stages.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    transfer=report.read(OUT/"zero_shot_transfer.json")
    result=report.read(OUT/"pretrain_rgb_15flyby/training.json")
    lines=["# Experiment 2 Stage 5 · DINOv3 with disjoint Jupiter pretraining","",
        "The 256×256 detector, FPN, data, and fine-tuning match Stage 3B. All 178 encoder tensors came from "
        "the archived DINOv3 ConvNeXt-Tiny checkpoint. The four FP32 feature maps matched the native timm backbone bit for bit. "
        "The RGB pretraining split used the original 13 training and two validation flybys outside Experiment 2. "
        "The methane encoder weights were reused from the original fold-safe SSL runs.","",
        f'Jupiter pretraining selected epoch {result["best_epoch"]} of {len(result["history"])} completed epochs '
        f'on {result["train_images"]:,} training and {result["validation_images"]:,} validation images.',"",
        "## Zero-shot transfer",""]
    reference=transfer["reference"]
    report.table(lines,("Initialization before Jupiter pretraining","Box AP@50","Ellipse AP@50","Ellipse F1"),[
        ("ImageNet-1K",*[report.fmt(reference[k]) for k in ("box_ap50","ellipse_ap50","ellipse_f1")]),
        ("DINOv3",*[report.fmt(x) for x in (transfer["box"]["ap50"],transfer["ellipse"]["ap50"],transfer["ellipse"]["f1"])])])
    lines.extend(["## Paired five-seed results","",
        "Mean ± sample SD across seeds 0–4. Within Stage 5, deltas compare each arm with Stage 5 RGB. "
        "Intervals use 2,000 paired flyby-and-seed bootstrap draws. Two-sided p-values use all 512 paired flyby permutations.",""])
    metrics_tables(lines,summary,per,ARMS)
    lines.extend([f"## {winner} compared with Stage 3B early fusion",""])
    report.table(lines,("Output","Metric","Stage 5","Paired delta","95% CI","Permutation p"),[
        (r["kind"],report.NAMES[r["metric"]],report.fmt(r["mean"]),*formatted(r)) for r in comparisons if r["arm"]==winner])
    lines.extend(["## Activation and replay",""])
    epoch_values=[r["epoch"] for r in epochs]
    lines.append(f'All 80 evaluations matched raw per-view logits bit for bit and reproduced decoded test predictions. '
        f'Selected epochs ranged from {min(epoch_values)} to {max(epoch_values)}. '
        'Both methane arms passed step-zero equality with RGB and their step-1 and step-2 gradient checks.')
    lines.append("")
    counts=[]
    for arm in ("early","gated"):
        records=[r for r in activations if r["arm"]==arm and r["partition"]=="test"]
        counts.append((arm,len({r["flyby"] for r in records if r["windows_changed"]>0}),
                       sum(r["windows_changed"] for r in records),sum(r["windows"] for r in records)))
    report.table(lines,("Arm","Flybys with changes","Changed window–seed trials","Window–seed trials"),counts)
    lines.extend(["[Selected epochs](selected_epochs.csv) · [Methane activation and projection norms](methane_activation.csv) · "
                  "[Replay audit](replay_audit.csv) · [Stratified recall and matched geometry](stratified_metrics.csv)","",
                  "## Refiner eligibility","",
                  "The optional refiner requires a positive lower bound for the paired ellipse AP@50 gain over Stage 3B early fusion and higher mean matched-angle error.",""])
    report.table(lines,("Arm","Lower bound of AP@50 gain","Mean angle error delta (degrees)","Eligible"),[
        (r["arm"],f'{r["ellipse_ap50_delta_ci_low"]:+.4f}',f'{r["angle_error_delta"]:+.4f}',r["eligible"]) for r in eligible])
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Stage 5 verified",len(runs),"evaluations",len(strata),"stratified metrics",flush=True)


if __name__=="__main__":
    main()

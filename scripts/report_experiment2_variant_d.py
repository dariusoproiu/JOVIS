"""Report the fixed Stage 2 A–D comparison on PJ33 and PJ34."""
import csv
import hashlib

import numpy as np

import report_experiment2_stage2 as report
import run_experiment2_stage1 as s1
from run_experiment2_stage2 import ARCHITECTURES
from run_experiment2_variant_d import OUTPUT
from score_experiment2_stage2 import DETECTION, GEOMETRY, Ranked


def main():
    report.ARMS=list("ABCD")
    fixed={r["id"]:r for r in s1.scene_records(s1.FIXED) if r["split"]=="test"}
    comparison=[]; flybys=[]; seeds=[]
    rng=np.random.default_rng(20261211)
    draws=rng.multinomial(2,[.5,.5],size=2000)
    seed_draws=rng.multinomial(3,[1/3]*3,size=2000)
    for arch in ARCHITECTURES:
        data={}
        for arm in report.ARMS:
            for seed in range(3):
                path=OUTPUT/arch/arm/f"seed_{seed}"
                result=report.load(path/"result.json")
                assert result["epochs"]==80 and result["replay_exact"]
                assert min(result["gradient_norms"])>0 if arm!="A" else not result["gradient_norms"]
                with (path/"best.pt").open("rb") as file:
                    assert hashlib.file_digest(file,"sha256").hexdigest()==result["best_sha256"]
                assert set(result["test_ids"])==set(fixed)
                rows=[fixed[i] for i in result["test_ids"]]
                predictions=result["predictions"]
                threshold=result["threshold"]
                for kind in report.KINDS:
                    assert Ranked(rows,predictions,threshold,kind).metrics()==result["test"][kind]
                data[arm,seed]=rows,predictions,[threshold]*len(rows)
        c,f,s=report.aggregate(arch,data,draws,seed_draws)
        comparison.extend(c);flybys.extend(f);seeds.extend(s)
    for name,data in (("comparison.csv",comparison),("per_flyby.csv",flybys),("per_seed.csv",seeds)):
        report.dump_csv(OUTPUT/name,data)

    with (OUTPUT/"imputation_support.csv").open(newline="",encoding="utf-8") as file:
        support=list(csv.DictReader(file))
    lines=["# Fixed Stage 2 A–D comparison","",
           "The 30 fixed test windows on PJ33 and PJ34 contain 27 labeled vortices. Same 80-epoch protocol, 256×256 inputs, and three detector seeds as the grouped benchmark. D uses the corresponding Experiment 4 U-Net seed. Its training flybys were PJ22, 27, 28, 29, 30, 32, 35, 36 and validation flybys were PJ25 and PJ31. Neither upstream split contains PJ33 or PJ34. The shared PJ31 validation flyby was also used for detector checkpoint and confidence selection.",
           "", "All 24 detector checkpoints reproduced the exact predicted boxes, ellipses, and confidences after reload. Only the fixed split was scored for D.",
           "", "## Imputation support","",
           "D preserves the original paired measured methane values and passes the original measurement mask. Quality-screened pixels with certified RGB and nearby methane context can receive predictions outside scored regions. The paired RGB and annotations are identical to the A–C arms. The two windows with no certified independent gap mask retain the measured channel only.",
           ""]
    report.table(lines,("Split","Windows with fills","Native gap pixels","Quality-screened pixels","Filled pixels inside score mask"),
                 [(group,sum(int(r["estimate_pixels"])>0 for r in support if r["split"]==group),
                   *[sum(int(r[k]) for r in support if r["split"]==group) for k in ("native_gap_pixels","quality_gap_pixels","eligible_inside_score")])
                  for group in s1.PARTS])
    lines.extend(["Intervals use 2,000 paired flyby-and-seed bootstrap draws. With two test flybys they are sensitive to flyby composition.",""])
    for kind,keys in (("box",DETECTION),("ellipse",DETECTION),("ellipse",GEOMETRY)):
        lines.extend([f'## {kind.title()} '+("geometry" if keys==GEOMETRY else "detection"),""])
        display=[]
        for arch in ARCHITECTURES:
            for variant in report.ARMS:
                values={r["metric"]:r for r in comparison if (r["architecture"],r["kind"],r["variant"])==(arch,kind,variant)}
                cells=[]
                for key in keys:
                    r=values[key]
                    text=f'{report.fmt(r["mean"])} ± {report.fmt(r["std"])}'
                    if r["ci_low"] is not None:
                        text+=f' <br>Δ {r["paired_delta"]:+.4f} [{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}]'
                    cells.append(text)
                display.append((arch,variant,*cells))
        report.table(lines,("Architecture","Variant",*[report.NAMES[k] for k in keys]),display)
    (OUTPUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Fixed A–D report verified: 24 exact replays",flush=True)


if __name__=="__main__":
    main()


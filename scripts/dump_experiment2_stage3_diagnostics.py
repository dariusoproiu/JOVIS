"""Freeze the Stage 2 diagnostics before running Stage 3."""
import csv
from pathlib import Path
import shutil

SOURCE=Path("outputs/experiment_2_stage2")
OUT=Path("outputs/experiment_2_stage3")
WANTED={"ap75","precision","recall","fp_window","ellipse_iou","center_px","major_pct","minor_pct","angle_deg"}


def csv_rows(name):
    with (SOURCE/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lines=["# Stage 3 Phase A · Frozen Stage 2 diagnostics","",
           "Values are means and sample SDs across seeds 0–2. Intervals are paired flyby-and-seed bootstrap intervals against RGB.","",
           "| Architecture | Arm | Target | Metric | Mean ± SD | Paired Δ [95% CI] |",
           "|---|---|---|---|---:|---|"]
    for row in csv_rows("comparison.csv"):
        if row["metric"] not in WANTED:
            continue
        def number(key):
            return float(row[key])
        delta=f'{number("paired_delta"):+.4f} [{number("ci_low"):+.4f}, {number("ci_high"):+.4f}]' if row["paired_delta"] else "—"
        lines.append(f'| {row["architecture"]} | {row["variant"]} | {row["kind"]} | {row["metric"]} | {number("mean"):.4f} ± {number("std"):.4f} | {delta} |')
    lines+=["","## Contrast and size","",
            "| Architecture | Arm | Stratum | Vortices | Box recall | Ellipse recall |",
            "|---|---|---|---:|---:|---:|"]
    rows=csv_rows("stratified_metrics.csv")
    strata={}
    for row in rows:
        if row["dimension"] in ("contrast","size") and row["metric"] in ("box_recall","ellipse_recall"):
            key=tuple(row[k] for k in ("architecture","variant","group","objects"))
            strata.setdefault(key,{})[row["metric"]]=(
                f'{float(row["mean"]):.4f} ± {float(row["std"]):.4f}' if row["std"] else "—")
    for key,values in strata.items():
        lines.append("| "+" | ".join((*key,values["box_recall"],values["ellipse_recall"]))+" |")
    lines+=["","## Overlay cases","",
            "The gallery used raw methane B, selected by validation AP@50 for each architecture. "
            "Each of the six recovery cases gained one matched vortex and removed one or two false positives. "
            "On G00084_shifted, methane fragmented a vortex into competing ellipses and added three false positives. "
            "On X0236, the methane ellipse missed the IoU match and added one false positive.",""]
    result="\n".join(lines)
    (OUT/"stage2_diagnostics.md").write_text(result,encoding="utf-8")
    for file in ("comparison.csv","stratified_metrics.csv","overlay_examples.csv"):
        shutil.copyfile(SOURCE/file,OUT/f"stage2_{file}")
    print(result)


if __name__=="__main__":
    main()


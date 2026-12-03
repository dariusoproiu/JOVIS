"""Apply the same frozen geometry checks on all three flyby splits; retain an audit ledger."""
import csv
import json
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import rasterio
from revise_observed_corpus import OUT,rows
from run_label_calibration_batch import STAGE
from test_withheld_vortex_crops import run_crop

def main():
    dest=STAGE/"crop_review"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True,exist_ok=False)
    sources={r["catalog_index"]:r for r in rows(OUT/"phase5_dataset_manifest.csv")}
    work=[]
    for f in sorted((STAGE/"alignment_status").glob("JNCR*.json")):
        status=json.loads(f.read_text())
        if status["state"]!="checked":raise ValueError(f)
        work.append((STAGE/status["run"],"batch"))
    for folder in sorted((OUT/"local_registration_checks").glob("*")):
        if (folder/"catalogue_support.csv").is_file():work.append((folder,"development_pilots"))
    records=[]
    for folder,group in work:
        selected=[r for r in rows(folder/"catalogue_support.csv") if r["priority_for_independent_confirmation"]=="True"]
        existing={}
        for f in folder.glob("withheld_crops_*/crop_results.csv"):
            for r in rows(f):
                if r["index"] in existing:raise ValueError("Multiple prior evaluations")
                existing[r["index"]]=r
        for r in selected:
            idx=r["catalog_index"]; c=sources[idx]; pair=c["pair"]
            report=existing.get(idx)
            if report is None and c["split"]!="train":
                points=[{s:float(row[s]) for s in ("x","y","dx","dy")} for row in rows(folder/(r["pair"]+"_controls.csv"))]
                with rasterio.open(STAGE/"products"/pair/"methane_label_geometry.tif") as m,rasterio.open(c["product"]) as g,rasterio.open(OUT/"source_masks"/(pair+".tif")) as mask:
                    if not(m.crs==g.crs==mask.crs and m.transform.almost_equals(g.transform) and m.transform.almost_equals(mask.transform)):raise ValueError(pair)
                    report=run_crop(c,points,m,g,3,mask,dest)
            report=report or {}
            n=int(report.get("tested",0)); passed=int(report.get("passed",0))
            safe=float(report.get("safe_fraction",0));roi=float(report.get("vortex_safe",0))
            if n>passed:decision="measured_offset_above_limit"
            elif not report:decision="outside_testable_extent"
            elif safe<.8 or roi<.95:decision="insufficient_safe_coverage"
            elif not n:decision="no_measurable_window"
            else:decision="passed_measured_windows_and_coverage"
            records.append(dict(index=idx,group=group,pair=pair,split=c["split"],orbit=c["orbit"],tested=n,passed=passed,safe_fraction=safe,vortex_safe=roi,decision=decision))
    if len(set(r["index"] for r in records))!=len(records):raise ValueError("Duplicate crop")
    with (dest/"crop_decisions.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    for split in ["train","validation","test"]:
        a=[r for r in records if r["split"]==split];ok=[r for r in a if r["decision"].startswith("passed_")]
        print(split,len(a),dict(Counter(r["decision"] for r in a)), "passing orbits",dict(Counter(r["orbit"] for r in ok)), "passing pairs",len(set(r["pair"] for r in ok)),flush=True)
    print(dest)
if __name__=="__main__":main()

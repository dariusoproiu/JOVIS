"""Build a conservative RGB candidate release from the audit decisions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil

from scan_phase7_clean_photos import COHORTS, scene_records, write_rows
from export_phase7_training_geometry import coco_export


def table(path):
    with path.open(newline="",encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def copy_asset(source, output):
    if not output.is_file():
        output.parent.mkdir(parents=True,exist_ok=True)
        try:
            output.hardlink_to(source)
        except OSError:
            shutil.copyfile(source,output)


def dump(path, values):
    path.write_text(json.dumps(values,indent=2,allow_nan=False),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("previous_audit",type=Path)
    parser.add_argument("full_scan",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--visual-decisions",type=Path,nargs="*")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    quarantines = defaultdict(set)
    ambiguous_ids = set()
    for row in table(args.previous_audit/"photo_adjudication.csv"):
        quarantines[row["id"]].add(row["finding"])
    for row in table(args.previous_audit/"concentric_annotation_candidates.csv"):
        ambiguous_ids.update(map(int,row["catalogue_ids"].split()))
    for row in table(args.full_scan/"conflicting_outlines.csv"):
        quarantines[row["id"]].add("Outline conflict in repeated source scan")
    for row in table(args.full_scan/"exact_duplicates.csv"):
        quarantines[row["id"]].add("Exact duplicate with ambiguous original outline")
    for row in table(args.full_scan/"structural_findings.csv"):
        quarantines[row["id"]].add(row["issue"])
    for file in args.visual_decisions or []:
        for row in table(file):
            if row["decision"] in {"artifact","ambiguous","exclude"}:
                quarantines[row["id"]].add(row["finding"])
    counts, decisions = defaultdict(Counter), []
    for cohort in COHORTS:
        source = args.source/cohort
        dest = args.output/cohort
        dest.mkdir()
        kept = []
        for record in scene_records(source/"manifest.jsonl"):
            ident = str(record["id"])
            split = record["split"]
            bound_to = {item["catalogue_id"] for item in record["objects"]} & ambiguous_ids
            reasons = set(quarantines[ident])
            if bound_to:
                reasons.add("Catalogue identity shared with visually confirmed concentric outline cluster")
            if reasons:
                decisions.append(dict(dataset=cohort,id=ident,orbit=record["orbit"],split=split,
                                       labels=len(record["objects"]),reasons=" | ".join(sorted(reasons)),
                                       catalogues=" ".join(map(str,sorted(bound_to)))))
                counts[cohort][(split,"quarantined")]+=1
                continue
            image=source/record["image"]
            image_dest=(args.output/"rgb_geometry"/"images"/f"{ident}.png")
            copy_asset(image.resolve(strict=True),image_dest)
            if cohort!="rgb_geometry":
                # COCO consumers may resolve file_name independently from manifest.jsonl.
                copy_asset(image_dest,dest/"images"/f"{ident}.png")
            mask=source/record["score_mask"]
            relative=f"masks/{ident}.png"
            copy_asset(mask.resolve(strict=True),dest/relative)
            kept.append(dict(record,image=f"images/{ident}.png",score_mask=relative))
            counts[cohort].update({(split,"scenes"):1,(split,"ellipses"):len(record["objects"]),
                                   (split,"backgrounds"):int(not record["objects"])})
        with (dest/"manifest.jsonl").open("w",encoding="utf-8") as file:
            for record in kept:
                file.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
        for split in ("train","validation","test"):
            selected=[r for r in kept if r["split"]==split]
            if not selected or not counts[cohort][split,"ellipses"] or not counts[cohort][split,"backgrounds"]:
                raise ValueError(f"{cohort}/{split} lacks positive or negative data")
            (dest/f"instances_{split}.json").write_text(json.dumps(coco_export(dest,selected),
                  separators=(",",":"),allow_nan=False),encoding="utf-8")
    summary={name:{split:{kind:counts[name][split,kind] for kind in ("scenes","ellipses","backgrounds","quarantined")}
             for split in ("train","validation","test")} for name in COHORTS}
    write_rows(args.output/"quarantined.csv",decisions)
    dump(args.output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()


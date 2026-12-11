"""Stage the authorized Stage 3 datasets from the local handoff."""
import csv
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ARCHIVE=Path(r"C:\Users\Darius\Downloads\JOVIS_COLLEAGUE_HANDOFF_2026-12-06.zip")
DATA=Path("data/phase7_clean_2026-12-06")
EXP2={27,28,29,30,31,32,33,34,36}
RGB_ALLOWED=set(range(13,27))|{35}
VAL={17,25}


def extract(archive,name):
    relative=PurePosixPath(name.removeprefix("JOVIS/"))
    assert not relative.is_absolute() and ".." not in relative.parts and ":" not in str(relative)
    target=Path(*relative.parts)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        temp=target.with_suffix(target.suffix+".part")
        with archive.open(name) as a,temp.open("wb") as b:
            shutil.copyfileobj(a,b)
        temp.replace(target)


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        names=set(archive.namelist())
        assert RGB_ALLOWED.isdisjoint(EXP2)
        for group in ("rgb_geometry","rgb_precise_consensus"):
            dest=DATA/"rgb_candidate_v9"/group
            prefix="JOVIS/"+dest.as_posix()+"/"
            manifest=[json.loads(line) for line in archive.read(prefix+"manifest.jsonl").splitlines()]
            rows=[r for r in manifest if r["orbit"] in RGB_ALLOWED]
            assert {r["orbit"] for r in rows}==RGB_ALLOWED
            for row in rows:
                for key in ("image","score_mask"):
                    extract(archive,prefix+row[key])
            dest.mkdir(parents=True,exist_ok=True)
            with (dest/"stage3_disjoint_manifest.jsonl").open("w",encoding="utf-8") as file:
                file.writelines(json.dumps(row)+"\n" for row in rows)
            for label,flybys in (("train",RGB_ALLOWED-VAL),("validation",VAL)):
                use=[r for r in rows if r["orbit"] in flybys]
                print(group,label,"images",len(use),"ellipses",sum(len(r["objects"]) for r in use),
                      "flybys",sorted({r["orbit"] for r in use}),flush=True)
        dest=DATA/"methane_candidate_v6/rgb_to_methane"
        prefix="JOVIS/"+dest.as_posix()+"/"
        rows=list(csv.DictReader(io.StringIO(archive.read(prefix+"manifest.csv").decode("utf-8-sig"))))
        assert len(rows)==695
        for row in rows:
            extract(archive,prefix+row["patch_path"])
        extract(archive,prefix+"manifest.csv")
        extract(archive,"JOVIS/data/phase5/catalog/JVH_vortices.json")
        for product in {r["pair"].split("__")[0] for r in rows}:
            label=f"JOVIS/data/phase4/labels/{product}.LBL"
            if label in names:
                extract(archive,label)
        print("Staged all 695 Experiment 3 samples and available methane NASA labels",flush=True)


if __name__=="__main__":
    main()


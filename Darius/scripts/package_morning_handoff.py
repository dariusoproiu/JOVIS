"""Create new transfer archives, verify their contents, and test the standalone checkout."""
import csv,hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path,PurePosixPath
from zipfile import ZipFile,ZIP_DEFLATED
from revise_observed_corpus import ROOT,OUT,checksum,rows
from run_label_calibration_batch import STAGE

def main():
    exp=ROOT/"data/phase6_checked_experiment"
    verify=rows(exp/"preview_verification.csv")
    if len(verify)!=169 or any(int(r["mismatched_display_pixels"]) for r in verify):raise ValueError("Preview check incomplete")
    if json.loads((exp/"cpu_run/training_history.json").read_text())["epochs"]!=10:raise ValueError("Incomplete training")
    handoff=ROOT/"GPU_HANDOFF_2026-11-26.md"
    essentials={handoff,*[ROOT/"scripts"/n for n in ("train_phase6_unet_baseline.py","run_phase6_checked_pilot.py","check_portable_phase6.py")],*[p for p in exp.rglob("*") if p.is_file() and p.name!="checksums.csv"]}
    fig=exp/"review_sheets";fig.mkdir(exist_ok=True)
    for source in (ROOT/"data/phase6_single_strip").glob("checked_*.png"):
        out=fig/source.name;shutil.copyfile(source,out);essentials.add(out)
    for source in (ROOT/"data/phase6_checked_windows").glob("observations_*.png"):
        out=fig/source.name;shutil.copyfile(source,out);essentials.add(out)
    with (exp/"checksums.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["path","sha256"])
        for file in sorted(essentials):w.writerow([file.relative_to(ROOT).as_posix(),checksum(file)])
    essentials.add(exp/"checksums.csv")
    def member(p):return "JOVIS/"+p.relative_to(ROOT).as_posix()
    def write_files(z,files):
        for p in sorted(files):z.write(p,member(p))
    def finish(tmp,dest):
        with ZipFile(tmp) as z:
            if z.testzip() or len(z.namelist())!=len(set(z.namelist())):raise IOError("Archive verification failed")
        if dest.exists():raise FileExistsError(dest)
        os.rename(tmp,dest)
        print(dest,dest.stat().st_size,checksum(dest),flush=True)
    small=ROOT.parent/"JOVIS_VERIFIED_PHASE6_2026-11-26.zip"
    tmp=small.with_suffix(".building.zip")
    with ZipFile(tmp,"x",ZIP_DEFLATED,compresslevel=3) as z:write_files(z,essentials)
    with tempfile.TemporaryDirectory(prefix="jovis_portable_test_") as directory:
        with ZipFile(tmp) as z:z.extractall(directory)
        subprocess.run([sys.executable,"-B","scripts/check_portable_phase6.py","--device","cpu"],cwd=Path(directory)/"JOVIS",check=True)
    finish(tmp,small)
    extra=set(essentials)
    extra.update((ROOT/"scripts").glob("*.py"))
    extra.update(p for p in OUT.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".npz",".png",".tif",".csv",".md",".json",".lbl"})
    # Preserve native projected strip values and ordering as well as the final rasters.
    for d in [OUT/"geometry_products",OUT/"geometry_pilot",OUT/"limb_adjusted_pj27",STAGE/"framelets"]:
        for name in ["map.cub","success"]:
            extra.update(d.rglob(name))
    for d in [STAGE,ROOT/"data/phase6_checked_windows",ROOT/"data/phase6_single_strip"]:
        extra.update(p for p in d.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".json",".csv",".tif",".npz",".png",".md"})
    extra.update((ROOT/"data/phase4/labels").glob("*.LBL"))
    override={member(p) for p in extra}
    original=ROOT.parent/"JOVIS_GPU_TRANSFER_2026-11-25.tar.gz"
    full=ROOT.parent/"JOVIS_PROJECT_2026-11-26.zip"
    tmp=full.with_suffix(".building.zip")
    with ZipFile(tmp,"x",ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        with tarfile.open(original,"r|gz") as t:
            for m in t:
                if not m.isfile() or m.name in override:continue
                if not m.name.startswith("JOVIS/") or ".." in PurePosixPath(m.name).parts:raise ValueError(m.name)
                with t.extractfile(m) as s,z.open(m.name,"w",force_zip64=True) as dst:shutil.copyfileobj(s,dst,1024*1024)
        write_files(z,extra)
    finish(tmp,full)
if __name__=="__main__":main()

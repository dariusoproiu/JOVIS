"""Check each completed staged projection and test supported training crops on withheld pixels."""
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import time
import traceback
from assess_local_registration import main as assess
from measure_registration_coverage import main as measure
from test_withheld_vortex_crops import main as crop_test
from run_label_calibration_batch import STAGE,REV1,read,record,clock

def main():
    location=STAGE/"alignment_status"
    location.mkdir(exist_ok=True)
    lock=location/"monitor.lock"
    with lock.open("x") as f:f.write(str(os.getpid()))
    try:
        manifest=read(REV1/"phase5_dataset_manifest.csv")
        splits={r["pair"]:r["split"] for r in manifest}
        entries={}
        while True:
            batch=json.loads((STAGE/"progress.json").read_text())
            completed={k for k,v in batch["pairs"].items() if v["status"]=="reprojected_pending_alignment"}
            for pair in sorted(completed-set(entries)):
                result_path=location/(pair+".json")
                if result_path.exists():
                    entries[pair]=json.loads(result_path.read_text());continue
                try:
                    key=re.search(r"_(\d{2}M\d+)_",pair)[1]
                    run=assess([key],STAGE)
                    measure(run)
                    eligible=sum(r["priority_for_independent_confirmation"]=="True" for r in read(run/"catalogue_support.csv"))
                    checks=crop_test(run,STAGE) if eligible and splits[pair]=="train" else []
                    output=dict(state="checked",completed_at=clock(),run=run.relative_to(STAGE).as_posix(),split=splits[pair],supported_ellipses=eligible,training_pilot_crops=len(checks),training_pilot_windows=sum(r["tested"] for r in checks),training_pilot_windows_within_two=sum(r["passed"] for r in checks),released_for_training=False)
                except Exception as ex:
                    output=dict(state="needs_inspection",error=str(ex),traceback=traceback.format_exc())
                record(result_path,output);entries[pair]=output
                print(pair,output["state"],flush=True)
            pending=sum(batch["counts"].get(k,0) for k in ("queued","running"))
            state="waiting_for_calibration" if pending else "finished"
            stale=pending and time.time()-(STAGE/"progress.json").stat().st_mtime>3600
            if stale:state="calibration_progress_stale"
            record(location/"summary.json",dict(updated_at=clock(),state=state,calibration_pending_at_last_read=pending,alignment_counts=dict(Counter(e["state"] for e in entries.values())),supported_ellipses=sum(e.get("supported_ellipses",0) for e in entries.values()),training_pilot_crops=sum(e.get("training_pilot_crops",0) for e in entries.values()),training_release=False))
            if not pending or stale:break
            time.sleep(15)
    finally:
        if lock.is_file() and lock.read_text()==str(os.getpid()):lock.unlink()
if __name__=="__main__":main()

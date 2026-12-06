"""Report where independent held-out controls actually bracket catalogue vortices."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from assess_local_registration import HALF,save
from revise_observed_corpus import OUT,rows

def main(folder):
    run=Path(folder).resolve()
    valid_roots=[OUT/"local_registration_checks",OUT.parent/"qc_revision_2/label_calibration/local_registration_checks"]
    if run.parent not in [p.resolve() for p in valid_roots]:
        raise ValueError("Expected an existing local-registration run")
    result=[]
    for key in sorted({r["pair"] for r in json.loads((run/"summary.json").read_text())}):
        controls=[]
        for role in ["spatial_blocks","protected_panels"]:
            f=run/(key+"_"+role+".csv")
            if f.exists():controls+=rows(f)
        controls=sorted(controls,key=lambda c:(float(c["y"]),float(c["x"])))
        records=[r for r in rows(OUT/"phase5_dataset_manifest.csv") if key in r["pair"]]
        for r in records:
            center=np.array([float(r["column"]),float(r["row"])])
            radii=np.array([float(r["ellipse_radius_columns"]),float(r["ellipse_radius_rows"])])
            half_crop=3500000/float(r["source_pixel_size_x_m"])
            good=[]; failed=0;worst=0.
            for c in controls:
                xy=np.array([float(c["x"]),float(c["y"])])
                if np.max(abs(xy-center))>half_crop:continue
                err=float(c["after"])
                worst=max(worst,err)
                if err>2:failed+=1;continue
                if all(np.max(abs(xy-other))>=2*HALF for other in good):
                    good.append(xy)
            bracket=False
            if len(good)>=3:
                try:
                    planes=ConvexHull(np.array(good)-center).equations
                    # Exact support function of an axis-aligned ellipse in each hull normal direction.
                    bracket=bool(np.all(np.linalg.norm(planes[:,:2]*radii,axis=1)+planes[:,2]<=1e-8))
                except QhullError:pass
            result.append(dict(pair=key,catalog_index=r["catalog_index"],split=r["split"],disjoint_passing_controls_in_crop=len(good),failing_controls_in_crop=failed,worst_measured_residual=worst if good or failed else "",ellipse_bracketed=bracket,priority_for_independent_confirmation=bracket and failed==0))
    save(run/"catalogue_support.csv",result)
    for pair in sorted({r["pair"] for r in result}):
        rr=[r for r in result if r["pair"]==pair]
        print(pair,"crops",len(rr),"with a passing control",sum(r["disjoint_passing_controls_in_crop"]>0 for r in rr),"with fully bracketed ellipse and no observed failure",sum(r["priority_for_independent_confirmation"] for r in rr))
if __name__=="__main__":main(sys.argv[1])

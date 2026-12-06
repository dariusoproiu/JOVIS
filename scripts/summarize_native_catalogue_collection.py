"""Write an observation-pair index with exposure paths, actual support, and prior training status."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'data/phase5/annotation_first/native_collection'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    inventory={r['pid']:r for r in rows(out/'downloaded.csv')}
    upstream=rows(out/'eligible_pairs.csv')
    groups=defaultdict(list)
    for r in rows(out/'camera_centre_samples.csv'):groups[r['methane'],r['rgb']].append(r)
    old={r['pair'] for r in rows(ROOT/'data/annotation_first_experiment/manifest.csv')}
    totals=[]
    for r in upstream:
        m,c=r['methane'],r['rgb'];hits=groups[m,c]
        if not hits:continue
        assert m in inventory and c in inventory
        sizes=[float(z['min_estimated_diameter_px']) for z in hits]
        totals.append(dict(**r,matched_catalogue_centres=len(hits),estimated_at_least_8px=sum(n>=8 for n in sizes),prior_training_dataset_pair=m+'__'+c in old,methane_file=inventory[m]['image'],rgb_file=inventory[c]['image'],methane_archive=inventory[m]['url'],rgb_archive=inventory[c]['url']))
    totals.sort(key=lambda r:-r['estimated_at_least_8px'])
    with (out/'catalogued_observation_pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,totals[0]);w.writeheader();w.writerows(totals)
    ids={r['catalog_index'] for group in groups.values() for r in group}
    ids8={r['catalog_index'] for group in groups.values() for r in group if float(r['min_estimated_diameter_px'])>=8}
    controls=[r for r in rows(out.parent/'centre_checks/oriented_windows.csv') if float(r['oriented_fraction'])>=.95]
    detected={(r['methane']+'__'+r['rgb'],r['catalog_index']) for group in groups.values() for r in group}
    summary=dict(eligible_pairs=len(upstream),matched_pairs=len(totals),unique_rgb=len({r['rgb'] for r in totals}),unique_methane=len({r['methane'] for r in totals}),flybys=len({r['orbit'] for r in totals}),unique_catalogue_ids=len(ids),resolved_pairs=sum(r['estimated_at_least_8px']>0 for r in totals),resolved_ids=len(ids8),associations=sum(len(x) for x in groups.values()),prior_pairs_in_matches=sum(r['prior_training_dataset_pair'] for r in totals),matched_controls=sum((r['pair'],r['index']) in detected for r in controls),total_controls=len(controls))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()

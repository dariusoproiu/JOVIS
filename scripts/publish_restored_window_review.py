"""Publish repair outcomes and verify candidate arrays without changing the frozen dataset."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from revise_observed_corpus import ROOT,rows,table

base=ROOT/'data/image_review'
dest=base/'restored_window_review'

def run():
    groups=defaultdict(list)
    catalog=rows(dest/'window_audit.csv');grid=rows(dest/'uncatalogued_screen.csv')
    details=rows(dest/'gallery_detail_seams.csv')
    candidates=[]
    splits={r['orbit']:r['split'] for r in rows(ROOT/'phase5_dataset_manifest.csv')}
    frozen=rows(ROOT/'data/phase6_checked_experiment/manifest.csv')
    oldpairs={r['pair'] for r in frozen};overlap={}
    for r in frozen:overlap.setdefault(r['pair'],[]).append((int(r['native_x']),int(r['native_y'])))
    for r in catalog+grid:
        pair=r['pair'];key=r.get('index',f"grid_{r['x']}_{r['y']}")
        if r.get('seam_improved')=='True':groups[pair].append((key,pair+'_'+key+'.png'))
        if r['status']!='candidate_window':continue
        f=dest/'windows'/(pair+'_'+key+'.npz')
        with np.load(f) as z:
            assert z['observed'].shape==(4,128,128) and z['valid_mask'].sum()==int(r['strict_pixels'])
            assert np.isfinite(z['observed']).all() and z['observed'].min()>=0
        x,y=int(r['x']),int(r['y'])
        matches=[max(0,128-abs(x-X))*max(0,128-abs(y-Y)) for X,Y in overlap.get(pair,[])]
        orbit=str(int(pair.split('_')[2].split('M')[0]))
        candidates.append(dict(pair=pair,window=f.name,role=splits.get(orbit,'unassigned flyby'),source_in_current_experiment=pair in oldpairs,
                           strict_pixels=r['strict_pixels'],largest_spatial_overlap_with_current_window=max(matches,default=0)))
    for r in details:
        if r['seam_improved']=='True':groups[r['pair']].insert(0,('Gallery native detail',r['pair']+'_detail.png'))
    links=[]
    for p,images in sorted(groups.items()):
        listing=[]
        for label,name in images:
            f=dest/'seams'/name
            with Image.open(f) as im:im.load()
            listing.append(f'<a href="seams/{name}">{label}</a>')
        links.append(f'<section id="{p}"><h2>{p.split("__")[0]}</h2><p>'+ ' | '.join(listing)+'</p></section>')
    table(dest/'candidate_manifest.csv',candidates)
    (dest/'index.html').write_text('<!doctype html><meta charset=utf-8><title>JOVIS methane seam repairs</title><style>body{font:16px system-ui;max-width:75rem;margin:2rem auto;padding:1rem}h2{font-size:1.05rem}p{line-height:1.6}</style><h1>Methane seam repairs</h1><p>Each comparison uses the same location and brightness scale. Strip brightness offsets were fitted on alternating spatial blocks. Published views reduced median disagreement on reserved blocks and mean disagreement for each tested strip pair. Grey marks missing or out-of-range samples. The right panel is for visual review. Model candidates retain the measured intensities and mask strip boundaries.</p><p><a href="window_audit.csv">Restored catalogue windows</a> | <a href="uncatalogued_screen.csv">Distributed reconstruction screen</a> | <a href="gallery_detail_seams.csv">Gallery detail checks</a> | <a href="candidate_manifest.csv">Candidate window manifest</a></p>'+''.join(links),encoding='utf8')
    print('Catalogue states:',Counter(r['status'] for r in catalog),'grid states:',Counter(r['status'] for r in grid))
    print('gallery repairs',sum(r['seam_improved']=='True' for r in details),'out of',len(details),'counts',len(candidates),Counter(r['role'] for r in candidates),'new sources',len({r['pair'] for r in candidates}-oldpairs))
    print('screened parents',len({r['pair'] for r in grid}),'aligned untraced parents',len({r['pair'] for r in grid if r['status']=='alignment_pass_source_not_retained'}))
if __name__=='__main__':run()

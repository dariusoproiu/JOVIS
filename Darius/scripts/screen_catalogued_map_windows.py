"""Check local alignment and rotated vortex support on the separate 8-bit PDS maps."""
import csv, json
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from build_checked_windows import offset
from collect_catalogued_observations import OUT,ROOT,cat,write
from measure_oriented_catalogue_windows import params_to_shape
from stage_phase4b_alternate_rgb import parse_label
def screen():
    groups=defaultdict(list)
    for row in csv.DictReader((OUT/'map_centre_matches.csv').open()):groups[int(row['orbit'])].append(row)
    products={(int(r['orbit']),r['code']):r for r in csv.DictReader((OUT/'map_products.csv').open())}
    (OUT/'aligned_windows').mkdir(exist_ok=True)
    def orbit(job):
        orbit,rows=job
        def read(k):
            r=products[orbit,k];h=parse_label((ROOT/r['label']).read_text())
            return np.memmap(ROOT/r['image'],np.uint8,'r',shape=(int(h['BANDS']),int(h['LINES']),int(h['LINE_SAMPLES'])))
        p=read('P');h=read('H');out=[]
        for row in rows:
            x,y,i=map(int,(row['x'],row['y'],row['catalog_index']))
            r=dict(**row,ellipse_pixels=0,coverage=0,red_green='',blue_green='',methane_green='',status='edge',file='')
            out.append(r)
            if y<64 or y+64>p.shape[1]:continue
            cols=(x+np.arange(-64,64))%p.shape[2]
            bands=np.concatenate([b[:,y-64:y+64,:][:,:,cols] for b in (p,h)])
            valid=((bands>0)&(bands<255)).all(0)
            e=cat[i];lat=np.deg2rad(float(e['lat']));ratio=1-.06487;re=71492e3
            rl=re/np.sqrt(1+(ratio*np.tan(lat))**2)
            rt=rl/(np.cos(lat)*(np.sin(lat)**2+(np.cos(lat)/ratio)**2))
            poly=params_to_shape((0,0,float(e['rx']),float(e['ry']),float(e['angle'])))
            xx,yy=np.array(poly.exterior.coords).T
            xx=64+(((2880-((float(e['lon'])+180)%360-180)*16)%5760)-x)+np.rad2deg(xx*7e6/384/rl)*16
            yy=64+(1440-float(e['lat'])*16-y)+np.rad2deg(yy*7e6/384/rt)*16
            r['status']='outline_outside_crop'
            if min(xx.min(),yy.min())<0 or max(xx.max(),yy.max())>=128:continue
            mask=Image.new('1',(128,128));ImageDraw.Draw(mask).polygon(list(zip(xx.tolist(),yy.tolist())),fill=1);roi=np.asarray(mask)
            r['ellipse_pixels']=int(roi.sum());r['coverage']=round(float(valid[roi].mean()),5)
            r['status']='insufficient_support'
            if roi.sum()<24 or r['coverage']<.95 or not valid.all():continue
            r['status']='alignment_unverified'
            for j,k in [(0,'red_green'),(2,'blue_green'),(3,'methane_green')]:
                d=offset(bands[j].astype(np.float32),bands[1].astype(np.float32))
                if d is None or d>2:break
                r[k]=round(d,4)
            else:
                r['status']='map_alignment_pass'
                r['file']=f'aligned_windows/PJ{orbit}_{i}.npz'
                np.savez_compressed(OUT/r['file'],colour_in_file_order=bands[:3],measured_methane=bands[3],vortex_mask=roi)
        return out
    with ThreadPoolExecutor(4) as pool: summary=[v for batch in pool.map(orbit,sorted(groups.items())) for v in batch]
    write('map_window_checks.csv',summary);print(Counter(v['status'] for v in summary),flush=True)
if __name__=='__main__':screen()

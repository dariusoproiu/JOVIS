"""Cache reconstructed NAIF geometry for the annotated close-pass observations."""
from datetime import datetime
from pathlib import Path
import csv,re,urllib.request
from concurrent.futures import ThreadPoolExecutor
from stage_phase4b_alternate_rgb import download
root=Path(__file__).resolve().parents[1]
out=root/'data/phase5/annotation_first/camera_kernels'
out.mkdir(exist_ok=True)
def main():
    dates={datetime.strptime(r['methane'].split('_')[1],'%Y%j').strftime('%y%m%d') for r in csv.DictReader((root/'data/phase5/annotation_first/native_collection/eligible_pairs.csv').open())}
    tasks=[]
    for kind,pattern in [('ck',r'juno_sc_rec_(\d{6})_(\d{6})_v\d+.bc'),('spk',r'spk_rec_(\d{6})_(\d{6})_\d{6}.bsp')]:
        url=f'https://naif.jpl.nasa.gov/pub/naif/JUNO/kernels/{kind}/'
        html=urllib.request.urlopen(url,timeout=40).read().decode()
        names=re.findall(r'href="([^"]+)"',html)
        chosen=set()
        for date in dates:
            # Use reconstructed kernels, including adjoining daily boundaries if necessary.
            candidates=sorted(n for n in names if (m:=re.fullmatch(pattern,n)) and m[1]<=date<=m[2])
            if not candidates:print('missing',kind,date,flush=True)
            chosen.update(candidates)
        tasks.extend((url+n,out/n) for n in sorted(chosen))
    with ThreadPoolExecutor(4) as pool:list(pool.map(lambda a:download(*a),tasks))
    print('kernels cached',len(tasks),flush=True)
if __name__=='__main__':main()

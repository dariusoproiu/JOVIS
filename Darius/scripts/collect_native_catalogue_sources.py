"""Enumerate every indexed RGB and methane combination within the project's 180-second pairing interval on JVH flybys."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from bisect import bisect_left,bisect_right
import csv,sys,re,json
from stage_phase4b_alternate_rgb import download,md5_file,parse_label,scalar,integer
from collect_catalogued_observations import ROOT,OUT,products,orbits
base=OUT.parent/'native_collection';base.mkdir(exist_ok=True)
def rows(f):
    with f.open(encoding='utf-8-sig') as src:return list(csv.DictReader(src))
def write(f,records):
    with f.with_suffix('.partial').open('w',newline='') as s:
        w=csv.DictWriter(s,list(records[0]));w.writeheader();w.writerows(records)
    f.with_suffix('.partial').replace(f)
def main():
    archive={}
    for f in sorted((ROOT/'data/phase3b/indexes').glob('*_INDEX.TAB')):
        for r in csv.reader(f.open()):
            pid=r[3].strip();v=products.get(pid.split('_V')[0])
            if not v or v[0]!=pid or v[4] not in 'CM' or r[12].strip()!='JUPITER' or 'content free' in r[7].lower():continue
            archive[pid]=(v,datetime.fromisoformat(r[4].strip()).timestamp())
    pairs=[]
    for orbit in sorted(orbits):
        cs=sorted((t,p) for p,(v,t) in archive.items() if v[3]==orbit and v[4]=='C');times=[t for t,p in cs]
        for m,(v,t) in archive.items():
            if v[3]!=orbit or v[4]!='M':continue
            for tc,c in cs[bisect_left(times,t-180):bisect_right(times,t+180)]:
                pairs.append(dict(orbit=orbit,methane=m,rgb=c,gap_s=round(abs(t-tc),3)))
    write(base/'eligible_pairs.csv',pairs)
    obs=sorted({v for r in pairs for v in (r['methane'],r['rgb'])})
    if 'images' in sys.argv:
        hits=rows(base/'predicted_pair_footprints.csv')
        obs=sorted({r[k] for r in hits for k in ('methane','rgb') if int(r['catalogue_centres'])>0})
    prior=[]
    if 'retry' in sys.argv:
        prior=rows(base/'downloaded.csv')
        obs=[pid for pid in obs if pid not in {r['pid'] for r in prior}]
    known={}
    for folder in ['data/phase3b/rdr','data/phase3b_core/labels','data/phase4/labels','data/phase4b/alternate_sources','data/phase5/annotation_first/pds_maps/source_rdr']:
        for f in (ROOT/folder).rglob('*'):
            if f.suffix.upper() in {'.LBL','.IMG'}:known[f.name]=f
    def get(pid):
        v=archive[pid][0];url=v[1]
        # Some archive indexes list only a basename.
        if '/DATA/' not in url:url=url.rsplit('/',1)[0]+f'/DATA/RDR/JUPITER/ORBIT_{v[3]:02d}/'+pid+'.LBL'
        label=known.get(pid+'.LBL',base/'labels'/(pid+'.LBL'))
        if not label.exists() or md5_file(label)!=v[2]:
            label=base/'labels'/(pid+'.LBL')
            try:download(url,label)
            except RuntimeError:download(url.replace('planetarydata.jpl.nasa.gov/img','pds-imaging.jpl.nasa.gov'),label)
        assert md5_file(label)==v[2],pid
        h=parse_label(label.read_text());assert scalar(h['PRODUCT_ID'])==pid
        image=known.get(pid+'.IMG',base/'images'/(pid+'.IMG'))
        if 'images' in sys.argv:
            size=integer(h['FILE_RECORDS'])*integer(h['RECORD_BYTES'])
            if not image.exists():
                try:download(url[:-3]+'IMG',image,expected_bytes=size)
                except RuntimeError:download(url[:-3].replace('planetarydata.jpl.nasa.gov/img','pds-imaging.jpl.nasa.gov')+'IMG',image,expected_bytes=size)
            assert image.stat().st_size==size and md5_file(image)==scalar(h['MD5_CHECKSUM']).lower(),pid
        return dict(pid=pid,orbit=v[3],filter=v[4],label=label.relative_to(ROOT).as_posix(),image=image.relative_to(ROOT).as_posix(),url=url[:-3]+'IMG',expected_md5=scalar(h['MD5_CHECKSUM']).lower())
    def attempt(pid):
        try:return get(pid)
        except Exception as err:return dict(pid=pid,error=str(err))
    with ThreadPoolExecutor(7) as ex: results=list(ex.map(attempt,obs))
    errors=[r for r in results if 'error' in r]
    if errors:write(base/('image_errors.csv' if 'images' in sys.argv else 'label_errors.csv'),errors)
    if not errors and 'images' in sys.argv and (base/'image_errors.csv').exists():
        (base/'image_errors.csv').write_text('pid,error\n')
    done=prior+[r for r in results if 'error' not in r]
    write(base/('downloaded.csv' if 'images' in sys.argv else 'labels.csv'),done)
    print(len(pairs),'eligible pairs;',len(done),'observations',flush=True)
if __name__=='__main__':main()

"""Retrieve and inventory the official JunoCam global maps for every JVH catalogue orbit."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, json, re
from collections import defaultdict
import numpy as np
from stage_phase4b_alternate_rgb import download, parse_label, scalar, integer, md5_file

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/phase5/annotation_first/pds_maps'
OUT.mkdir(parents=True,exist_ok=True)
def write(name,records):
    if not records: return
    dest=OUT/name
    with dest.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    dest.with_suffix('.partial').replace(dest)
cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
orbits={int(e['perijove']) for e in cat}
products={}
for f in sorted((ROOT/'data/phase3b/indexes').glob('*_INDEX.TAB')):
    for r in csv.reader(f.open()):
        pid=r[3].strip()
        match=re.fullmatch(r'JNCR_\d{7}_(\d+)([HPCRM])\d{5}_V(\d+)',pid)
        if not match or int(match[1]) not in orbits: continue
        url='https://planetarydata.jpl.nasa.gov/img/data/juno/'+f.name.split('_INDEX')[0]+'/'+r[13].strip()
        key=pid.split('_V')[0]
        if key not in products or pid>=products[key][0]:products[key]=(pid,url,r[15].strip(),int(match[1]),match[2])
maps=[r for r in products.values() if r[4] in ('H','P')]
def get(r,folder):
    pid,url,md5,orbit,code=r
    directory=OUT/folder
    label=directory/(pid+'.LBL')
    download(url,label)
    assert md5_file(label)==md5,pid
    raw=label.read_text();h=parse_label(raw)
    assert scalar(h['PRODUCT_ID'])==pid
    name=scalar(h['^IMAGE']);assert Path(name).name==name
    # Reuse any raw already staged by the project.
    options=[ROOT/'data/phase4b/alternate_sources'/name,ROOT/'data/phase3b_core'/name]
    existing=next((f for f in options if f.is_file()),None)
    image=existing or directory/name
    size=integer(h['LINES'])*integer(h['LINE_SAMPLES'])*integer(h.get('BANDS','1'))*(integer(h['SAMPLE_BITS'])//8)
    if not existing:download(url[:-3]+'IMG',image,expected_bytes=size)
    assert image.stat().st_size==size and md5_file(image)==scalar(h['MD5_CHECKSUM']).lower(),pid
    return dict(pid=pid,orbit=orbit,code=code,label=str(label.relative_to(ROOT)),image=str(image.relative_to(ROOT)),url=url[:-3]+'IMG',bytes=size,md5=scalar(h['MD5_CHECKSUM']).lower(),filter=h['FILTER_NAME'],source_ids=' '.join(re.findall(r'JNCE_\d{7}_\d+[A-Z]\d{5}_V\d+',raw)))
def main():
    with ThreadPoolExecutor(5) as ex: inventory=list(ex.map(lambda r:get(r,'maps'),maps))
    write('map_products.csv',inventory)
    by=defaultdict(dict)
    for r in inventory:by[r['orbit']][r['code']]=r
    matches=[];sources=set()
    for orbit,p in sorted(by.items()):
        if not all(k in p for k in ('P','H')):continue
        def grid(k):
            r=p[k];h=parse_label((ROOT/r['label']).read_text())
            assert scalar(h['COORDINATE_SYSTEM_NAME'])=='PLANETOGRAPHIC' and scalar(h['POSITIVE_LONGITUDE_DIRECTION'])=='WEST'
            assert scalar(h['MAP_PROJECTION_TYPE'])=='SIMPLE CYLINDRICAL' and scalar(h['BAND_STORAGE_TYPE'])=='BAND_SEQUENTIAL'
            n=int(h['BANDS']);height=int(h['LINES']);width=int(h['LINE_SAMPLES']);res=float(h['MAP_RESOLUTION'].split()[0])
            assert int(h['SAMPLE_BITS'])==8 and width==360*res and height==180*res and float(h['CENTER_LONGITUDE'])==0 and float(h['CENTER_LATITUDE'])==0
            return np.memmap(ROOT/r['image'],np.uint8,'r',shape=(n,height,width)),res,float(h['SAMPLE_PROJECTION_OFFSET']),float(h['LINE_PROJECTION_OFFSET'])
        g=grid('P');m=grid('H')
        assert g[1:]==m[1:] and m[0].shape[0]==1
        a,res,x0,y0=g;b=m[0]
        for i,e in enumerate(cat):
            if int(e['perijove'])!=orbit:continue
            x=int(np.floor(x0-((float(e['lon'])+180)%360-180)*res))%a.shape[2]
            y=int(np.floor(y0-float(e['lat'])*res))
            if not 1<=y<a.shape[1]-1:continue
            cols=np.arange(x-1,x+2)%a.shape[2]
            c=a[:,y-1:y+2,:][:,:,cols];d=b[:,y-1:y+2,:][:,:,cols]
            if not ((c>0)&(c<255)).all() or not ((d>0)&(d<255)).all():continue
            matches.append(dict(catalog_index=i,orbit=orbit,p_map=p['P']['pid'],h_map=p['H']['pid'],rgb_bands=a.shape[0],x=x,y=y,lat=e['lat'],west_lon=e['lon']))
            sources.update(p['P']['source_ids'].split()+p['H']['source_ids'].split())
    write('map_centre_matches.csv',matches)
    source_products=[products[e.replace('JNCE','JNCR').split('_V')[0]] for e in sorted(sources) if e.replace('JNCE','JNCR').split('_V')[0] in products]
    with ThreadPoolExecutor(5) as ex: source_files=list(ex.map(lambda r:get(r,'source_rdr'),source_products))
    write('source_products.csv',source_files)
    print('map products, paired centre matches, source exposures, matched source products:',len(inventory),len(matches),len(sources),len(source_files),flush=True)
if __name__=='__main__':main()

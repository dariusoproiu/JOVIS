"""Trace same-flyby JVH centres to real detector samples using reconstructed SPICE geometry (WSL)."""
from pathlib import Path
import csv,json,re,sys
from collections import defaultdict,Counter
import numpy as np
import spiceypy as sp
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'data/phase5/annotation_first'
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rr):
    if not rr:return
    with p.with_suffix('.partial').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
    p.with_suffix('.partial').replace(p)
def keywords(p):
    return dict(re.findall(r'^\s*([\w^]+)\s*=\s*(.+?)\s*$',p.read_text(),re.M))
def main():
    k=ROOT/'data/isisdata';j=k/'juno/kernels';b=k/'base/kernels'
    for f in [b/'lsk/naif0012.tls',b/'pck/pck00009.tpc',b/'spk/de405.bsp',b/'spk/jup310.bsp',max((j/'sclk').glob('*.tsc')),max((j/'fk').glob('*.tf')),j/'ik/juno_junocam_v03.ti',*sorted((out/'camera_kernels').glob('*.bsp')),*sorted((out/'camera_kernels').glob('*.bc'))]:sp.furnsh(str(f))
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text());by=defaultdict(list)
    for i,e in enumerate(cat):by[int(e['perijove'])].append(i)
    lab={};img={}
    for folder in ['data/phase4/labels','data/phase3b_core/labels','data/phase4b/alternate_sources','data/phase5/annotation_first/pds_maps/source_rdr']:
        for f in (ROOT/folder).glob('*.LBL'):lab[f.stem]=f
    for folder in ['data/phase3b/rdr','data/phase4b/alternate_sources','data/phase5/annotation_first/pds_maps/source_rdr']:
        for f in (ROOT/folder).rglob('*.IMG'):img[f.stem]=f
    pairs={(r['methane'],r['rgb']) for r in rows(out/'all_alternate_rgb_options.csv')}|{(r['methane'],r['rgb']) for r in rows(out/'all_projected_matches.csv')}
    extended='--extended' in sys.argv
    predict='--predict' in sys.argv
    dst=out/'native_collection' if extended else out
    prefix='predicted_' if predict else 'camera_'
    if extended:
        pairs={(r['methane'],r['rgb']) for r in rows(dst/'eligible_pairs.csv')}
        for r in rows(dst/'labels.csv'):
            lab[r['pid']]=ROOT/r['label']
            f=ROOT/r['image']
            if f.is_file():img[r['pid']]=f
        if not predict:
            for r in rows(dst/'downloaded.csv'):img[r['pid']]=ROOT/r['image']
    seen={};ledger=[]
    for pid in sorted({v for pair in pairs for v in pair}):
        orbit=int(pid.split('_')[2][:2])
        if orbit not in by:continue
        status=dict(pid=pid,status='',centres=0)
        ledger.append(status)
        if pid not in lab or (not predict and pid not in img):status['status']='missing_source';continue
        labtext=lab[pid].read_text();h=keywords(lab[pid]); ids=np.array(by[orbit])
        pos=np.array([sp.pgrrec('JUPITER',np.deg2rad(float(cat[i]['lon'])),np.deg2rad(float(cat[i]['lat'])),0.,71492.,1-66854/71492) for i in ids])
        normal=pos/np.square([71492,71492,66854])
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        minor=np.array([float(min(cat[i]['rx'],cat[i]['ry']))*7000/384 for i in ids])
        bands=re.findall(r"'([A-Z]+)'",h['FILTER_NAME']); bands=bands or re.findall(r'(METHANE|BLUE|GREEN|RED)',h['FILTER_NAME'])
        codes={'METHANE':4,'BLUE':1,'GREEN':2,'RED':3}
        lines=int(h['LINES']);width=int(h['LINE_SAMPLES']);raw=None if predict else np.memmap(img[pid],'>u2','r',shape=(lines,width))
        records={};failed=0
        t0=sp.scs2e(-61,h['SPACECRAFT_CLOCK_START_COUNT'].strip('"'));dt=float(h['INTERFRAME_DELAY'].split()[0])+.001
        exp=float(h['EXPOSURE_DURATION'].split()[0])/1000
        for frame in range(lines//(128*len(bands))):
            et=t0+.06188+dt*frame+exp/2
            try:
                sc=sp.spkpos('JUNO',et,'IAU_JUPITER','NONE','JUPITER')[0]
                rot=sp.pxform('IAU_JUPITER','JUNO_JUNOCAM',et)
            except sp.utils.exceptions.SpiceyError:failed+=1;continue
            vec=pos-sc; xyz=vec@rot.T
            vis=(xyz[:,2]>0)&(np.abs(xyz[:,0])<xyz[:,2])&(np.abs(xyz[:,1])<xyz[:,2])&(np.einsum('ij,ij->i',normal,-vec)>0)
            if not vis.any():continue
            which=np.flatnonzero(vis);v=xyz[vis];
            # Conservative local sampling scale: slant range, emission-angle foreshortening,
            # and a 10% allowance for camera radial distortion over the active detector.
            dist=np.linalg.norm(vec[vis],axis=1)
            cos_em=np.einsum('ij,ij->i',normal[vis],-vec[vis])/dist
            diameter=2*minor[vis]*(10.95637/.0074)*cos_em/dist*.9
            u=v[:,:2]*(10.95637/.0074)/v[:,2,None]
            rr=(u*u).sum(1);u*= (1-5.9624209455667325e-8*rr+2.7381910042256151e-14*rr**2)[:,None]
            for ib,band in enumerate(bands):
                code=codes[band];key=f'INS-6150{code}_DISTORTION_Y'
                m=re.search(key+r'\s*=\s*(-?[\d.]+)',labtext)
                cy=float(m[1]) if m else sp.gdpool(key,0,1)[0]
                x=np.rint(u[:,0]+814.21).astype(int);y=np.rint(u[:,1]+cy).astype(int)
                ok=(x>=24)&(x<width-24)&(y>=6)&(y<122)
                for a in np.flatnonzero(ok):
                    line=(frame*len(bands)+ib)*128+y[a];cx=x[a]
                    chip=None if predict else raw[line-2:line+3,cx-2:cx+3]
                    if predict or np.all((chip>0)&(chip<(4000 if band=='METHANE' else 30000))):
                        record=records.setdefault(int(ids[which[a]]),{})
                        if band not in record or diameter[a]>record[band][2]:
                            record[band]=(int(cx),int(line),round(float(diameter[a]),3))
        seen[pid]={i:v for i,v in records.items() if len(v)==len(bands)}
        status.update(status='some_missing_pointing' if failed else 'traced',centres=len(seen[pid]))
    both=[];summary=[]
    for m,c in sorted(pairs):
        if m not in seen or c not in seen:continue
        common=seen[m].keys()&seen[c].keys()
        summary.append(dict(methane=m,rgb=c,catalogue_centres=len(common)))
        for i in sorted(common):
            both.append(dict(methane=m,rgb=c,catalog_index=i,orbit=cat[i]['perijove'],min_estimated_diameter_px=min(v[2] for v in [*seen[m][i].values(),*seen[c][i].values()]),methane_xy=seen[m][i]['METHANE'][:2],rgb_samples=json.dumps({k:v[:2] for k,v in seen[c][i].items()})))
    save(dst/(prefix+'observation_status.csv'),ledger);save(dst/(prefix+'pair_footprints.csv'),summary);save(dst/(prefix+'centre_samples.csv'),both)
    print(Counter(r['status'] for r in ledger),len(both),sum(bool(r['catalogue_centres']) for r in summary),flush=True)
if __name__=='__main__':main()

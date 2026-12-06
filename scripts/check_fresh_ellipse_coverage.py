"""Count catalogue ellipse coverage in previously unused flyby mask-review tiles."""
import json
from collections import defaultdict
import numpy as np
from investigate_framelet_repeatability import ROOT,dest,rows,table

tiles=defaultdict(list)
for f in sorted(dest.glob('*_fresh_tiles.json')):
    for r in json.loads(f.read_text()):
        with np.load(dest/'fresh_tiles'/r['file']) as z:
            tiles[r['pair']].append((r['x'],r['y'],z['strict'],z['diagnostic']))
out=[]
for c in rows(ROOT/'phase5_vortex_product_matches.csv'):
    windows=tiles.get(c['pair'])
    if not windows:continue
    x,y=int(c['column']),int(c['row'])
    a,b=float(c['ellipse_radius_columns']),float(c['ellipse_radius_rows'])
    if min(a,b)<=0:continue
    l,t=int(np.floor(x-a)),int(np.floor(y-b));r,s=int(np.ceil(x+a))+1,int(np.ceil(y+b))+1
    yy,xx=np.ogrid[t:s,l:r];roi=((xx-x)/a)**2+((yy-y)/b)**2<=1
    cover=np.zeros((3,*roi.shape),bool)
    for X,Y,m,n in windows:
        L,T=max(l,X),max(t,Y);R,B=min(r,X+128),min(s,Y+128)
        if R<=L or B<=T:continue
        sl=np.s_[T-t:B-t,L-l:R-l];src=np.s_[T-Y:B-Y,L-X:R-X]
        cover[0][sl]=True;cover[1][sl]|=m[src];cover[2][sl]|=n[src]
    if (cover[0]&roi).any():
        out.append(dict(pair=c['pair'],index=c['catalog_index'],**{k:float(v[roi].mean()) for k,v in zip(['any','strict','diagnostic'],cover)}))
if out:table(dest/'fresh_ellipses.csv',out)
print('intersecting pair/ellipse matches',len(out),'unique catalogue indices',len({r['index'] for r in out}))
for k in ['any','strict','diagnostic']:
    print(k,len({r['index'] for r in out if r[k]>=.95}),max((r[k] for r in out),default=0))

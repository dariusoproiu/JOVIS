"""Compare native detector strips, common-footprint losses, and displayed bright regions for every pair."""
from gallery_image_versions import publish
import csv,html,json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from PIL import Image,ImageDraw
from revise_observed_corpus import ROOT,rows,table

base=ROOT/'data/image_review'
gallery=base/'observed_gallery'
out=base/'cut_review'
out.mkdir(exist_ok=True)
source={r['pid']:r for r in rows(ROOT/'phase3b_core_pixel_metrics.csv')}
inv={r['pid_expected']:r for r in rows(ROOT/'phase3b_core_product_inventory.csv') if r['level'].lower()=='rdr'}
seams={r['pair']:r for r in rows(base/'native_details.csv')}
def stack(pid):
    rec=inv[pid];path=ROOT/source[pid]['path']
    h,w=int(rec['lines']),int(rec['line_samples'])
    assert path.stat().st_size==2*h*w
    return np.memmap(path,dtype='>u2',mode='r',shape=(h//128,128,w))

def raw_panel(frames):
    # Area means for illustration only. All brightness counts use native samples.
    thumb=np.stack([np.asarray(Image.fromarray(f.astype(np.float32)).resize((240,19),Image.Resampling.BOX)) for f in frames])
    v=thumb.reshape(-1,240)
    high=max(1,np.percentile(v,99.5))
    return Image.fromarray(np.uint8(255*np.clip(np.arcsinh(8*v/high)/np.arcsinh(8),0,1)))

def run():
    cards=[]; result=[]
    cache_file=out/"pair_findings.csv"
    prior={r["pair"]:r for r in rows(cache_file)} if cache_file.exists() else {}
    for row in rows(gallery/'verification.csv'):
        p=row['pair'];m,c=p.split('__')
        geo=json.loads((ROOT/'data/phase4/products'/p/'geometry.json').read_text())
        if p in prior and (out/(p+'.jpg')).exists():
            old=prior[p]
            raw_hot,raw_size,bottom,top,edge=[int(old[k]) for k in ('raw_methane_ge4000','raw_methane_pixels','raw_high_bottom20','raw_high_top20','raw_high_outer_32_columns')]
        else:
            raw=stack(m); flags=raw>=4000
            per_line=flags.sum(axis=(0,2));raw_hot=int(per_line.sum())
            per_col=flags.sum(axis=(0,1))
            rgb=stack(c);order=inv[c]['filter'].upper().replace('"','').split(',')
            order=[s.strip() for s in order]
            assert set(order)=={'BLUE','RED','GREEN'} and len(rgb)%3==0
            im=Image.new('RGB',(960,max(len(raw),len(rgb)//3)*19+30),'white');draw=ImageDraw.Draw(im)
            for i,(key,frames) in enumerate([('Red',rgb[order.index('RED')::3]),('Green',rgb[order.index('GREEN')::3]),('Blue',rgb[order.index('BLUE')::3]),('Methane',raw)]):
                im.paste(raw_panel(frames),(i*240,30));draw.text((i*240+6,7),key,fill='black')
            im.save(out/(p+'.jpg'),quality=91)
            raw_size=raw.size;bottom=int(per_line[-20:].sum());top=int(per_line[:20].sum());edge=int(per_col[:32].sum()+per_col[-32:].sum())
        with Image.open(gallery/'screen'/(p+'.png')) as sc:
            a=np.asarray(sc)
            marked=(a==[245,154,51]).all(2)
        cc,n=label(marked,structure=np.ones((3,3),int));sizes=np.bincount(cc.ravel())[1:]
        largest=int(max(sizes,default=0));s=seams.get(p,{})
        before=s.get('median_abs_difference_before');after=s.get('median_abs_difference_after')
        improve=bool(before and float(after)<float(before))
        omitted_rgb=geo['rgb_valid_pixels']-geo['overlap_pixels'];omitted_m=geo['methane_valid_pixels']-geo['overlap_pixels']
        rec=dict(pair=p,status=row['status'],raw_methane_ge4000=raw_hot,raw_methane_pixels=raw_size,
                 raw_high_bottom20=bottom,raw_high_top20=top,
                 raw_high_outer_32_columns=edge,
                 globe_flagged=int(marked.sum()),largest_connected_flag_pixels=largest,
                 globe_methane_samples=row['methane_samples'],rgb_only_map_pixels=omitted_rgb,
                 methane_only_map_pixels=omitted_m,paired_fraction_rgb=geo['overlap_fraction_of_rgb'],
                 paired_fraction_methane=geo['overlap_fraction_of_methane'],heldout_cutout_samples=s.get('heldout_samples',''),
                 median_difference_before=before,median_difference_after=after,cutout_median_improved=improve)
        assert int(marked.sum())==int(row['above_or_below_display_screen'])
        result.append(rec)
        href=lambda folder:'../observed_gallery/'+folder+'/'+p+'.png'
        link=f' | <a href="../native_details/{p}.png">Compare strip adjustment</a>' if s else ''
        cards.append(f'<article><h3>{m}</h3><a href="{href("planet")}"><img loading="lazy" src="{href("planet")}"></a><p>{html.escape(row["status"])}. Original map omitted {omitted_rgb:,} RGB-only and {omitted_m:,} methane-only pixels. Largest connected brightness flag on the globe: {largest:,} pixels.</p><a href="{p}.jpg">Original detector strips in all four bands</a> | <a href="{href("screen")}">Methane flags</a> | <a href="{href("detail")}">Native map crop</a>{link}</article>')
    table(out/'pair_findings.csv',result)
    (out/'index.html').write_text('<!doctype html><meta charset=utf-8><title>JOVIS image cuts</title><style>body{font:16px system-ui;margin:2em}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1.3em}img{width:100%}</style><h1>Image cuts across the 169 pairs</h1><p>Click the globe to enlarge. The original detector strips are unprojected, independently stretched and displayed in acquisition order, with each small strip shown at reduced resolution. Source and map locations do not line up on the page. The original paired map retains the shared footprint. Some methane previews use a separately corrected grid. Orange marks a measured brightness outside the working range. It does not identify a cause. Strip adjustments are display-only comparisons in a selected crop.</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    publish(out/"index.html",gallery)
    assert len(result)==169
    for start in range(0,len(result),28):
        contact=Image.new('RGB',(1000,((min(28,len(result)-start)+3)//4)*105),'white');d=ImageDraw.Draw(contact)
        for i,r in enumerate(result[start:start+28]):
            p=r['pair'];x=i%4*250;y=i//4*105
            with Image.open(gallery/'planet'/(p+'.png')) as g:
                view=g.crop((0,32,1280,672)).resize((174,87))
                contact.paste(view,(x,y))
            with Image.open(gallery/'screen'/(p+'.png')) as g:contact.paste(g.resize((75,75)),(x+174,y+6))
            d.text((x+3,y+87),p.split('_')[2],fill='black')
        contact.save(out/f'sheet_{start}.jpg',quality=89)

if __name__=='__main__':run()

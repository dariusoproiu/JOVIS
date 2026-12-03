"""Stage strictly masked training additions and preserve the published validation and test files."""
import json, shutil,zipfile
from collections import Counter
import numpy as np
import torch
from audit_restored_reconstruction import ROOT,audit,rows,table,offset
from run_phase6_checked_pilot import Windows
from train_phase6_unet_baseline import SmallUNet

def run():
    old=ROOT/'data/phase6_checked_experiment'
    exp=ROOT/'data/reconstruction_expansion'
    (exp/'windows').mkdir(parents=True,exist_ok=True)
    manifest=rows(old/'manifest.csv')
    splits={r['orbit']:r['split'] for r in rows(ROOT/'phase5_dataset_manifest.csv')}
    used={(r['pair'],int(r['native_x']),int(r['native_y'])) for r in manifest}
    for r in manifest:shutil.copyfile(old/r['patch_path'],exp/r['patch_path'])
    additions=[]
    def add(pair,x,y,path,mask_key,idx,origin):
        orbit=str(int(pair.split('_')[2].split('M')[0]))
        if splits.get(orbit)!='train' or (pair,x,y) in used:return
        with np.load(path) as z:
            a=z['observed'];m=z[mask_key].astype(bool)
            roi=z['vortex_mask'].astype(bool)&m if 'vortex_mask' in z else np.zeros_like(m)
        if m.sum()<1024:return
        assert a.shape==(4,128,128) and np.isfinite(a).all() and a.min()>=0 and a[0].max()<4000 and a[1:].max()<30000
        for b in a:
            v=offset(b,a[2])
            if v is None or v>2:return
        # Preserve all RGB samples. Only accepted methane samples contribute to the loss.
        target='windows/'+path.stem+'.npz'
        np.savez_compressed(exp/target,observed=a.astype('float32'),valid_mask=m.astype('uint8'),vortex_mask=roi.astype('uint8'))
        used.add((pair,x,y));manifest.append(dict(catalog_index=idx,pair=pair,orbit=orbit,split='train',color='',native_x=x,native_y=y,patch_path=target))
        additions.append(dict(pair=pair,x=x,y=y,source=origin,measured_pixels=int(m.sum()),patch_path=target))
    parent=ROOT/'data/framelet_repeatability'
    for ledger in sorted(parent.glob('*_fresh_tiles.json')):
        for r in json.loads(ledger.read_text()):
            add(r['pair'],r['x'],r['y'],parent/'fresh_tiles'/r['file'],'strict',-1,'previous disjoint-control validation')
    for file in ['window_audit.csv','uncatalogued_screen.csv']:
        for r in rows(audit/file):
            if r['status']!='candidate_window':continue
            idx=r.get('index');key=idx or f"grid_{r['x']}_{r['y']}"
            add(r['pair'],int(r['x']),int(r['y']),audit/'windows'/(r['pair']+'_'+key+'.npz'),'valid_mask',idx or -1,file)
    table(exp/'manifest.csv',manifest);table(exp/'additions.csv',additions)
    splitsets=[{r['orbit'] for r in manifest if r['split']==s} for s in ['train','validation','test']]
    assert not any(splitsets[i]&splitsets[j] for i in range(3) for j in range(i))
    for r in manifest:
        if r['split']!='train':assert (exp/r['patch_path']).read_bytes()==(old/r['patch_path']).read_bytes()
    train=[]
    for r in manifest:
        if r['split']=='train':
            with np.load(exp/r['patch_path']) as z:train.append(z['observed'][:,z['valid_mask'].astype(bool)])
    data=np.concatenate(train,axis=1)
    mean=data.mean(axis=1,dtype=float);std=data.std(axis=1,dtype=float)
    (exp/'normalization.json').write_text(json.dumps(dict(mean=mean.tolist(),std=std.tolist())))
    def fit(a):
        return np.linalg.lstsq(np.column_stack([np.ones(a.shape[1]),a[1:].T]),a[0],rcond=None)[0]
    coefs=[fit(np.concatenate(train[:len(train)-len(additions)],axis=1)),fit(data)]
    total=np.zeros(2);n=0
    for r in manifest:
        if r['split']=='validation':
            with np.load(exp/r['patch_path']) as z:a=z['observed'][:,z['valid_mask'].astype(bool)]
            for i,c in enumerate(coefs):total[i]+=abs(c[0]+c[1:]@a[1:]-a[0]).sum()
            n+=a.shape[1]
    dataset=Windows([dict(r,patch_path=str(exp/r['patch_path'])) for r in manifest],mean.astype('float32'),std.astype('float32'))
    model=SmallUNet(16).eval()
    with torch.no_grad():
        for i in range(len(dataset)):
            batch=dataset[i]
            assert batch['valid'].any() and torch.isfinite(model(batch['rgb'][None])).all()
    summary=dict(windows=dict(Counter(r['split'] for r in manifest)),training_sources=len({r['pair'] for r in manifest if r['split']=='train'}),added_training_windows=len(additions),
                 old_linear_validation_mae=total[0]/n,expanded_linear_validation_mae=total[1]/n)
    (exp/'results.json').write_text(json.dumps(summary,indent=2))
    info='Exploratory RGB-to-methane reconstruction dataset. The original validation and test files are preserved. Uncatalogued training windows use catalog_index -1 and an empty vortex mask. That mask supplies no vortex annotation. Train and score methane only with valid_mask. A new U-Net checkpoint has not been trained. From the extracted folder with the project Python environment, run python scripts/run_phase6_checked_pilot.py data/reconstruction_expansion gpu_run.'
    (exp/'README.txt').write_text(info)
    archive=ROOT.parent/'JOVIS_RECONSTRUCTION_EXPANSION.zip'
    with zipfile.ZipFile(archive.with_suffix('.zip.partial'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [exp/k for k in ['manifest.csv','additions.csv','normalization.json','results.json','README.txt']]+[exp/r['patch_path'] for r in manifest]+[ROOT/'scripts'/s for s in ('run_phase6_checked_pilot.py','train_phase6_unet_baseline.py')]:
            z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(archive.with_suffix('.zip.partial')) as z:assert z.testzip() is None
    archive.with_suffix('.zip.partial').replace(archive)
    print(summary)
if __name__=='__main__':run()

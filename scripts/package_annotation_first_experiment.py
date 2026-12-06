"""Build a portable flyby-disjoint reconstruction experiment and compare fixed regression baselines."""
import csv,json,shutil,zipfile
from collections import Counter
import numpy as np
import rasterio
from measure_oriented_catalogue_windows import ROOT,BASE,rows,table,outline

def run():
    dst=ROOT/'data/annotation_first_experiment';(dst/'windows').mkdir(parents=True,exist_ok=True)
    prev=ROOT/'data/reconstruction_expansion'
    cat=json.loads((ROOT/'data/phase5/catalog/JVH_vortices.json').read_text())
    manifest=rows(prev/'manifest.csv');initial_train_count=sum(r['split']=='train' for r in manifest)
    used={(r['pair'].split('__')[0],int(r['native_x']),int(r['native_y'])) for r in manifest}
    for r in manifest:
        shutil.copyfile(prev/r['patch_path'],dst/r['patch_path'])
        r['evaluation_set']='previous_74'
    records=rows(BASE/'oriented_windows.csv');sources={}
    try:
        for r in sorted(records,key=lambda t:(t['pair']!=t['methane_grid_parent'],-float(t['oriented_fraction']),t['file'])):
            parent=r['methane_grid_parent'];p=r['pair'];idx=r['index'];x,y=int(r['x']),int(r['y'])
            key=p.split('__')[0],x,y
            if key in used:continue
            used.add(key)
            if parent not in sources:sources[parent]=rasterio.open(ROOT/'data/phase4/products'/parent/'observed_rgb_methane.tif')
            roi,_,_=outline(cat[int(idx)],sources[parent],x,y)
            with np.load(BASE/'windows'/r['file']) as z:a=z['observed'];m=z['valid_mask'].astype(bool)
            assert a.shape==(4,128,128) and np.isfinite(a).all() and int(m.sum())==int(r['pixels'])
            target='windows/annotation_'+r['file']
            np.savez_compressed(dst/target,observed=a,valid_mask=m,vortex_mask=m&roi)
            manifest.append(dict(catalog_index=idx,pair=p,orbit=str(cat[int(idx)]['perijove']),split=r['split'],color=cat[int(idx)]['color'],native_x=x,native_y=y,patch_path=target,evaluation_set='catalogue_centres'))
    finally:
        for ds in sources.values():ds.close()
    orbit_sets=[{r['orbit'] for r in manifest if r['split']==s} for s in ('train','validation','test')]
    assert not any(orbit_sets[i]&orbit_sets[j] for i in range(3) for j in range(i))
    assert len({r['patch_path'] for r in manifest})==len(manifest)
    table(dst/'manifest.csv',manifest)
    def pixels(r):
        with np.load(dst/r['patch_path']) as z:return z['observed'][:,z['valid_mask'].astype(bool)].T.astype(float)
    def features(rgb,mean,std):
        a,b,c=np.clip((rgb-mean)/std,-8,8).T
        return np.column_stack([np.ones(len(rgb)),a,b,c,a*a,b*b,c*c,a*b,a*c,b*c])
    models={}
    for cohort in ('previous_74','expanded'):
        train=[r for r in manifest if r['split']=='train' and (cohort=='expanded' or r['evaluation_set']==cohort)]
        total=np.zeros(4);squares=np.zeros(4);count=0
        for r in train:
            a=pixels(r);total+=a.sum(0);squares+=(a*a).sum(0);count+=len(a)
        mean=total/count;std=np.sqrt(squares/count-mean**2)
        if cohort=='expanded':(dst/'normalization.json').write_text(json.dumps(dict(mean=mean.tolist(),std=std.tolist())))
        gram=np.zeros((10,10));cross=np.zeros(10)
        # The linear reference uses unclipped RGB as in the previous experiment.
        gl=np.zeros((4,4));cl=np.zeros(4)
        for r in train:
            a=pixels(r);f=features(a[:,1:],mean[1:],std[1:]);gram+=f.T@f;cross+=f.T@a[:,0]
            lin=np.column_stack([np.ones(len(a)),(a[:,1:]-mean[1:])/std[1:]])
            gl+=lin.T@lin;cl+=lin.T@a[:,0]
        for name,coef in [('linear',np.linalg.lstsq(gl,cl,rcond=None)[0]),('quadratic',np.linalg.lstsq(gram,cross,rcond=None)[0])]:
            models[cohort+'_'+name]=dict(mean=mean[1:].tolist(),std=std[1:].tolist(),coef=coef.tolist())
    def evaluate(model,rr):
        mae=0;n=0
        mu=np.array(model['mean']);sd=np.array(model['std']);coef=np.array(model['coef'])
        for r in rr:
            a=pixels(r);f=features(a[:,1:],mu,sd) if len(coef)==10 else np.column_stack([np.ones(len(a)),(a[:,1:]-mu)/sd])
            mae+=np.abs(f@coef-a[:,0]).sum();n+=len(a)
        return float(mae/n) if n else None
    fixed=lambda s:[r for r in manifest if r['split']==s and r['evaluation_set']=='previous_74']
    validation={k:evaluate(m,fixed('validation')) for k,m in models.items()}
    winner=min(validation,key=validation.get)
    testsets={'frozen_12':fixed('test'),'additional_annotations':[r for r in manifest if r['split']=='test' and r['evaluation_set']=='catalogue_centres']}
    metrics=dict(windows=dict(Counter(r['split'] for r in manifest)),pairs={s:len({r['pair'] for r in manifest if r['split']==s}) for s in ('train','validation','test')},validation_mae=validation,selected=winner,test_mae={label:{k:evaluate(models[k],group) for k in sorted({winner,'previous_74_linear','expanded_linear'})} for label,group in testsets.items()})
    (dst/'baselines.json').write_text(json.dumps(dict(models=models,metrics=metrics),indent=2))
    note='Catalogue-centred RGB to measured methane reconstruction. The valid_mask selects methane target pixels. Only windows with locally measured alignment and source-framelet checks are included. Splits are by flyby. Rows tagged previous_74 reproduce the earlier benchmark. Additional validation/test rows support a separate exploratory evaluation. The oriented vortex_mask is an annotated region, not a catalogue of verified background. To run the U-Net from the extracted directory: python scripts/run_phase6_checked_pilot.py data/annotation_first_experiment gpu_run'
    (dst/'README.txt').write_text(note)
    archive=ROOT.parent/'JOVIS_ANNOTATION_FIRST.zip';temp=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in [dst/r['patch_path'] for r in manifest]+[dst/n for n in ('README.txt','manifest.csv','normalization.json','baselines.json')]+[ROOT/'scripts'/n for n in ('run_phase6_checked_pilot.py','train_phase6_unet_baseline.py')]+[BASE/'oriented_windows.csv',BASE/'vortex_contrast_per_annotation.csv',BASE/'index.html']+list((BASE/'overlays').glob('*.png')):
            z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(archive)
    print(json.dumps(metrics),archive.stat().st_size)
if __name__=='__main__':run()

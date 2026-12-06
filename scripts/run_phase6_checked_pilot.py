"""Train and evaluate the existing U-Net on verified native windows with RGB-only inputs."""
import csv,json,sys,os
from pathlib import Path
from collections import defaultdict
import torch,numpy as np
from torch.utils.data import Dataset
from PIL import Image,ImageDraw
import train_phase6_unet_baseline as train

class Windows(Dataset):
    def __init__(self,rows,mean,std):
        self.rows=rows;self.mean=mean[:,None,None];self.std=std[:,None,None]
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        with np.load(self.rows[i]["patch_path"]) as z:
            a=(z["observed"]-self.mean)/self.std
            return dict(rgb=torch.from_numpy(a[1:]),methane=torch.from_numpy(a[:1]),valid=torch.from_numpy(z["valid_mask"][None].astype(np.float32)),vortex=torch.from_numpy(z["vortex_mask"][None].astype(np.float32)))

def main(root):
    os.chdir(root); manifest=Path("manifest.csv")
    with manifest.open(newline="") as f:rows=list(csv.DictReader(f))
    for r in rows:
        with np.load(r["patch_path"]) as z:
            assert np.isfinite(z["observed"]).all() and z["valid_mask"].any()
    sets=[{r["orbit"] for r in rows if r["split"]==s} for s in ["train","validation","test"]]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    folder=Path(sys.argv[2] if len(sys.argv)>2 else "cpu_run").resolve()
    folder.mkdir(exist_ok=False)
    train.MANIFEST=manifest;train.NORMALIZATION=Path("normalization.json");train.PatchDataset=Windows
    sys.argv=[__file__,"--epochs","10","--batch-size","4","--base-channels","16","--output-dir",str(folder)]
    train.main()
    ck=torch.load(folder/"best.pt",map_location="cpu",weights_only=False)
    model=train.SmallUNet(16);model.load_state_dict(ck["model"]);model.eval()
    norm=ck["normalization"];mean=np.array(norm["mean"],np.float32);std=np.array(norm["std"],np.float32)
    fit=[];target=[]
    for r in rows:
        if r["split"]=="train":
            with np.load(r["patch_path"]) as z:a=z["observed"];v=z["valid_mask"]>0
            fit.append(a[1:,v].T);target.append(a[0,v])
    x=np.concatenate(fit);y=np.concatenate(target);coef=np.linalg.lstsq(np.column_stack((np.ones(len(x)),x)),y,rcond=None)[0]
    totals=defaultdict(lambda:np.zeros(5));test=[r for r in rows if r["split"]=="test"]
    ds=Windows(test,mean,std);sheet=Image.new("RGB",(800,155*((len(test)+1)//2)),"white");draw=ImageDraw.Draw(sheet)
    with torch.no_grad():
        for i,r in enumerate(test):
            p=model(ds[i]["rgb"][None])[0,0].numpy()*std[0]+mean[0]
            with np.load(r["patch_path"]) as z:a=z["observed"];v=z["valid_mask"]>0;roi=z["vortex_mask"]>0
            linear=coef[0]+np.tensordot(coef[1:],a[1:],axes=(0,0))
            for label,mask in [("overall",v),("vortex",roi),("PJ"+r["orbit"],v)]:
                totals[label]+=np.array([mask.sum(),*[np.abs(est-a[0])[mask].sum(dtype=float) for est in (p,mean[0],np.median(y),linear)]])
            lo,hi=np.percentile(a[0,v],[1,99])
            def gray(b):
                pix=np.uint8(np.clip((b-lo)/max(hi-lo,1),0,1)*255);color=np.repeat(pix[:,:,None],3,axis=2);color[~v]=[38,50,65];return color
            x0=i%2*400;y0=i//2*155
            for dx,b in [(0,a[0]),(132,p)]:sheet.paste(Image.fromarray(gray(b)),(x0+dx,y0))
            draw.text((x0,y0+131),f"PJ{r['orbit']} #{r['catalog_index']} measured | predicted",fill="black")
    sheet.save(folder/"test_predictions.png")
    metrics={k:dict(pixels=int(v[0]),**{name:(float(s/v[0]) if v[0] else None) for name,s in zip(["unet_mae","mean_mae","median_mae","linear_rgb_mae"],v[1:])}) for k,v in totals.items()}
    (folder/"test_metrics.json").write_text(json.dumps(metrics,indent=2));print(metrics,flush=True)
if __name__=="__main__":main(Path(sys.argv[1]).resolve())

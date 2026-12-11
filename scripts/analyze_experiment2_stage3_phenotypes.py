"""Physical phenotype analysis using measured pixels and fold-specific residuals."""
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import spearmanr
from pyproj import CRS, Transformer
import rasterio
from sklearn.mixture import GaussianMixture
from sklearn.metrics import r2_score,silhouette_score
from sklearn.preprocessing import StandardScaler

import run_experiment2_stage1 as s1
from pretrain_experiment2_stage3_rgb import OUT
from score_experiment2_stage2 import ellipse_values,polygon

DIR=OUT/"phenotyping"
CHANNELS=("red","green","blue","redness","visible_brightness_contrast")


def footprint(ellipse,xx,yy):
    x,y,a,b,theta=ellipse
    c,s=np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))
    return np.square(((xx-x)*c+(yy-y)*s)/a)+np.square((-(xx-x)*s+(yy-y)*c)/b)


def collect():
    fixed=s1.scene_records(s1.FIXED)
    by_id={r["id"]:r for r in fixed}
    arrays=s1.read_arrays(fixed)
    angles=json.loads((s1.OUT/"angles.json").read_text())
    yy,xx=np.mgrid[:128,:128]
    derived={}
    objects=[]
    projections={}
    for fold in sorted((s1.DATA/"paired_flyby_folds").glob("fold_*")):
        rows=s1.scene_records(fold)
        train=[r for r in rows if r["split"]=="train"]
        test=[r for r in rows if r["split"]=="test"]
        stats=s1.fit(train,arrays,angles)
        for row in test:
            ident=row["id"]
            values,valid,_=arrays[ident]
            data=s1.preprocess(by_id[ident],arrays,angles,stats,128)[0]
            radiance_residual=data[5]*stats["residual_std"]
            derived[ident]=radiance_residual
            ellipses=[ellipse_values(o) for o in row["objects"]]
            ranges=[footprint(e,xx,yy) for e in ellipses]
            all_vortices=np.logical_or.reduce([d<=1 for d in ranges]) if ranges else np.zeros_like(valid)
            if ellipses and row["pair"] not in projections:
                path=Path("data/phase4/products")/row["pair"]/"observed_rgb_methane.tif"
                with rasterio.open(path) as image:
                    crs=CRS.from_user_input(image.crs)
                    projections[row["pair"]]=(image.transform,Transformer.from_crs(crs,crs.geodetic_crs,always_xy=True))
            for i,(ellipse,d) in enumerate(zip(ellipses,ranges,strict=True)):
                transform,inverse=projections[row["pair"]]
                sx,sy=map(int,Path(angles[ident]["source"]).stem.rsplit("_",2)[-2:])
                east,latitude=inverse.transform(*(transform*(sx+ellipse[0]+.5,sy+ellipse[1]+.5)))
                core=(d<=1)&valid
                annulus=(d>=1.2**2)&(d<=2.0**2)&~all_vortices&valid
                count=int(annulus.sum())
                rgb=values[1:,core].mean(1)
                ch4=values[0]
                med=float(np.median(ch4[core]))
                ann=float(np.median(ch4[annulus])) if count else None
                mad=float(np.median(np.abs(ch4[annulus]-ann))) if count else None
                contrast=(med-ann)/mad if count>=20 and mad else None
                a,b=ellipse[2:4]
                objects.append(dict(window=ident,object_index=i,fold=fold.name,flyby=row["orbit"],
                    crop_center_latitude_planetocentric_deg=angles[ident]["planetocentric_latitude"],
                    latitude_source="projected_ellipse_center",ellipse_latitude_planetocentric_deg=latitude,
                    ellipse_longitude_west_deg=(-east)%360,emission_angle_deg=angles[ident]["angle_deg"],
                    center_x=ellipse[0],center_y=ellipse[1],major_semiaxis_px=a,minor_semiaxis_px=b,
                    orientation_deg=ellipse[4]%180,area_px2=np.pi*a*b,aspect_ratio=a/b,
                    core_valid_pixels=int(core.sum()),annulus_valid_pixels=count,
                    methane_coverage=float(core.sum()/max((d<=1).sum(),1)),methane_median_rdr=med,
                    methane_annulus_median_rdr=ann,methane_annulus_mad_rdr=mad,methane_contrast=contrast,
                    ch4_local_mean=float(data[4,core].mean()),ch4_residual_mean_rdr=float(radiance_residual[core].mean()),
                    red=float(rgb[0]),green=float(rgb[1]),blue=float(rgb[2]),redness=float(rgb[0]/rgb[2]),
                    visible_brightness_contrast=float(np.log1p(values[1:,core]).mean()-np.log1p(values[1:,annulus]).mean()) if count else None))
    assert len(objects)==72
    return objects,by_id,arrays,derived


def analyses(objects):
    use=[o for o in objects if o["methane_contrast"] is not None]
    x=np.array([[r[k] for k in CHANNELS] for r in use])
    y=np.array([r["methane_contrast"] for r in use])
    orbit=np.array([r["flyby"] for r in use])
    # Regression is leave-one-flyby-out. All scaling is re-fit on the other flybys.
    groups=np.unique(orbit)
    designs={}
    for k in groups:
        a=orbit!=k
        scaler=StandardScaler().fit(x[a])
        train=np.column_stack((np.ones(a.sum()),scaler.transform(x[a])))
        val=np.column_stack((np.ones((~a).sum()),scaler.transform(x[~a])))
        designs[k]=(a,val@np.linalg.pinv(train))
    def predict(target):
        out=np.zeros(len(y))
        for a,w in designs.values():
            out[~a]=w@target[a]
        return out
    observed=predict(y)
    rho=float(spearmanr(y,observed).statistic)
    r2=float(r2_score(y,observed))
    rng=np.random.default_rng(20261211)
    permuted=[]
    for _ in range(2000):
        trial=y.copy()
        for k in groups:
            loc=orbit==k
            trial[loc]=rng.permutation(y[loc])
        permuted.append(float(spearmanr(trial,predict(trial)).statistic))
    p=(1+sum(abs(a)>=abs(rho) for a in permuted))/(len(permuted)+1)
    z=StandardScaler().fit_transform([[r["redness"],r["visible_brightness_contrast"],r["methane_contrast"]] for r in use])
    models=[GaussianMixture(n_components=k,n_init=10,random_state=0).fit(z) for k in range(1,5)]
    best=min(models,key=lambda m:m.bic(z))
    labels=best.predict(z)
    silhouettes={}
    for model in models:
        membership=model.predict(z)
        silhouettes[str(model.n_components)]=float(silhouette_score(z,membership)) if len(set(membership))>1 else None
    sil=silhouettes[str(best.n_components)]
    appearance=StandardScaler().fit_transform([[r[k] for k in ("red","green","blue","visible_brightness_contrast","area_px2","aspect_ratio")] for r in use])
    opportunities=[]
    for i,j in combinations(range(len(use)),2):
        if use[i]["window"]==use[j]["window"] or y[i]*y[j]>=0 or min(abs(y[i]),abs(y[j]))<.75:
            continue
        distance=float(np.linalg.norm(appearance[i]-appearance[j]))
        opportunities.append((distance,i,j))
    chosen=[]
    used=set()
    for distance,i,j in sorted(opportunities):
        if used.intersection((i,j)):
            continue
        used.update((i,j))
        chosen.append((distance,use[i],use[j]))
        if len(chosen)==4:
            break
    for o,cluster,fit in zip(use,labels,observed,strict=True):
        o["gmm_cluster"]=int(cluster)
        o["heldout_rgb_prediction"]=float(fit)
    for o in objects:
        o.setdefault("gmm_cluster",None)
        o.setdefault("heldout_rgb_prediction",None)
    stats=dict(total=len(objects),contrast_available=len(use),annulus_min_valid_pixels=20,
               rgb_predictors=list(CHANNELS),leave_one_flyby_out_r2=r2,spearman_rho=rho,
               spearman_within_flyby_permutation_p=p,permutations=2000,gmm_bic={str(m.n_components):float(m.bic(z)) for m in models},
               selected_gmm_components=best.n_components,silhouette=sil,silhouette_by_components=silhouettes,
               pairs=[dict(distance=d,first=f'{a["window"]}:{a["object_index"]}',second=f'{b["window"]}:{b["object_index"]}',
                           first_contrast=a["methane_contrast"],second_contrast=b["methane_contrast"]) for d,a,b in chosen])
    return stats,use,chosen


def figures(use,pairs,by_id,arrays,residual):
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    flybys=sorted({r["flyby"] for r in use})
    colors=dict(zip(flybys,plt.get_cmap("tab10").colors))
    for ax,key,title in zip(axes,("redness","visible_brightness_contrast"),("Red-to-blue radiance ratio","Visible core–annulus log contrast"),strict=True):
        for flyby in flybys:
            subset=[r for r in use if r["flyby"]==flyby]
            ax.scatter([r[key] for r in subset],[r["methane_contrast"] for r in subset],s=28,c=[colors[flyby]],label=f"PJ{flyby}",alpha=.8)
        ax.axhline(0,color=".55",lw=.8)
        ax.set(xlabel=title,ylabel="889 nm annulus contrast (MAD units)")
        for i,(_,a,b) in enumerate(pairs,1):
            ax.plot([a[key],b[key]],[a["methane_contrast"],b["methane_contrast"]],color="#202020",lw=.75,alpha=.55)
            for r in (a,b):
                ax.annotate(str(i),(r[key],r["methane_contrast"]),xytext=(4,4),textcoords="offset points",fontsize=8)
    axes[1].legend(frameon=False,ncols=2,fontsize=7)
    fig.savefig(DIR/"rgb_vs_ch4_phenotype_scatter.png",dpi=300)
    plt.close(fig)
    if not pairs:
        return
    fig,axes=plt.subplots(2*len(pairs),3,figsize=(8,2.2*len(pairs)*2),layout="constrained")
    for idx,(_,a,b) in enumerate(pairs):
        radiances=[arrays[r["window"]] for r in (a,b)]
        rgb_values=np.concatenate([np.log1p(x[1:,valid]).T for x,valid,_ in radiances])
        lo,hi=np.quantile(rgb_values,[.02,.98],axis=0)
        methane_values=np.concatenate([x[0,valid] for x,valid,_ in radiances])
        ch4_limits=np.quantile(methane_values,[.02,.98])
        for side,r in enumerate((a,b)):
            grid=axes[2*idx+side]
            key=r["window"]
            x,valid,_=arrays[key]
            bands=np.log1p(x[1:]).transpose(1,2,0)
            rgb=np.clip((bands-lo)/(hi-lo),0,1)*valid[:,:,None]
            layers=[rgb,np.ma.masked_where(~valid,x[0]),np.ma.masked_where(~valid,residual[key])]
            e=ellipse_values(by_id[key]["objects"][r["object_index"]])
            for i,ax in enumerate(grid):
                ax.set_axis_off()
                opts={} if i==0 else dict(cmap="gray",vmin=ch4_limits[0],vmax=ch4_limits[1]) if i==1 else dict(cmap="RdBu_r",vmin=-100,vmax=100)
                ax.imshow(layers[i],**opts)
                ax.add_patch(Polygon(polygon(e),closed=True,fill=False,edgecolor="#36efad",lw=1.1))
            for ax, title in zip(grid,(f'Pair {idx+1} · PJ{r["flyby"]} · {key}',
                f'Measured CH₄ · {r["methane_contrast"]:+.2f} MAD',"Fold-held-out CH₄ residual"),strict=True):
                ax.set_title(title,fontsize=8)
    fig.savefig(DIR/"visible_lookalikes_gallery.png",dpi=260)
    plt.close(fig)


def main():
    DIR.mkdir(exist_ok=True,parents=True)
    objects,by_id,arrays,derived=collect()
    stats,use,pairs=analyses(objects)
    with (DIR/"vortex_phenotypes_table.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,list(objects[0]))
        writer.writeheader()
        writer.writerows(objects)
    s1.write_json(DIR/"statistics.json",stats)
    figures(use,pairs,by_id,arrays,derived)
    (DIR/"report.md").write_text(
        "# Vertical morphology from measured 889 nm radiance\n\n"
        f'{stats["contrast_available"]} of 72 vortices had at least 20 valid annular pixels and positive annular MAD. '
        f'Leave-one-flyby-out RGB-only regression gave R² {stats["leave_one_flyby_out_r2"]:.3f}, '
        f'Spearman rho {stats["spearman_rho"]:.3f}, permutation p {stats["spearman_within_flyby_permutation_p"]:.4f}. '
        f'BIC selected {stats["selected_gmm_components"]} Gaussian component(s). '
        f'Silhouettes for the fitted alternatives are {stats["silhouette_by_components"]}; the one-component silhouette is undefined. '
        f'The gallery shows {len(pairs)} nonoverlapping appearance-matched pairs with opposite methane contrast.\n\n'
        "The annulus spans elliptical radii 1.2–2.0. Other annotated vortices are excluded. "
        "Residuals use the regression fitted on the corresponding paired training fold. Both projected ellipse-center and crop-center planetocentric latitude are recorded. "
        "Methane brightness contrasts alone do not establish circulation sense or absolute cloud-top height.\n",
        encoding="utf-8")
    print(stats,flush=True)


if __name__=="__main__":
    main()


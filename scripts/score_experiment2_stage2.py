"""Box and oriented-ellipse metrics for Stage 2."""
import cv2
import numpy as np

IOU_LEVELS=np.arange(50,100,5)/100
DETECTION=("ap50","ap75","ap50_95","f1","precision","recall","fp_window")
GEOMETRY=("ellipse_iou","center_px","major_pct","minor_pct","angle_deg")
PHASE=np.linspace(0,2*np.pi,96,endpoint=False)
CIRCLE=np.column_stack((np.cos(PHASE),np.sin(PHASE)))


def ellipse_values(obj):
    e=obj["ellipse"]
    return np.asarray([*e["center_xy"],*e["semiaxes"],e["clockwise_degrees"]],dtype=float)


def polygon(ellipse):
    x,y,a,b,theta=ellipse
    angle=np.deg2rad(theta)
    cs,sn=np.cos(angle),np.sin(angle)
    return ((CIRCLE*[a,b])@np.array([[cs,sn],[-sn,cs]])+[x,y]).astype(np.float32)


def overlap(a,b):
    if a.shape==(4,) and b.shape==(4,):
        inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
        return inter/max(1e-8,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)
    first,second=polygon(a),polygon(b)
    if np.any(np.minimum(first.max(0),second.max(0))<np.maximum(first.min(0),second.min(0))):
        return 0.
    inter,_=cv2.intersectConvexConvex(first,second,handleNested=True)
    total=cv2.contourArea(first)+cv2.contourArea(second)-inter
    return float(np.clip(inter/max(total,1e-8),0,1))


def errors(a,b,iou):
    return [iou,float(np.linalg.norm(a[:2]-b[:2])),100*abs(a[2]-b[2])/b[2],
            100*abs(a[3]-b[3])/b[3],abs((a[4]-b[4]+90)%180-90)]


def match(row,predictions,kind):
    truth = [ellipse_values(obj) if kind=="ellipse" else np.asarray(obj["box_xyxy"])
             for obj in row["objects"]]
    preds=sorted(predictions,key=lambda p:-p["score"])
    used=np.zeros((len(IOU_LEVELS),len(truth)),bool)
    hits=np.zeros((len(preds),len(IOU_LEVELS)),bool)
    matched=np.full(len(preds),-1)
    geometry=np.zeros((len(preds),5))
    for j,p in enumerate(preds):
        if not truth:
            break
        value=np.asarray(p[kind])
        ious=np.array([overlap(value,t) for t in truth])
        matrix=np.where(used,-1,ious)
        best=matrix.argmax(1)
        passes=matrix[np.arange(len(IOU_LEVELS)),best]>=IOU_LEVELS
        hits[j]=passes
        used[np.flatnonzero(passes),best[passes]]=True
        if passes[0]:
            matched[j]=best[0]
            if kind=="ellipse":
                geometry[j]=errors(value,truth[best[0]],ious[best[0]])
    return preds,hits,matched,geometry


class Ranked:
    def __init__(self,rows,predictions,cut,kind,flybys=None):
        flybys=sorted({r["orbit"] for r in rows}) if flybys is None else flybys
        self.flybys=flybys
        groups={orbit:i for i,orbit in enumerate(flybys)}
        self.truth=np.zeros(len(flybys),dtype=int)
        self.windows=np.zeros_like(self.truth)
        items=[]
        cuts=np.full(len(rows),cut) if np.isscalar(cut) else cut
        for row,pred,threshold in zip(rows,predictions,cuts,strict=True):
            group=groups[row["orbit"]]
            self.truth[group]+=len(row["objects"])
            self.windows[group]+=1
            ps,hits,_,geometry=match(row,pred,kind)
            items.extend((p["score"],group,threshold,hit,error) for p,hit,error in zip(ps,hits,geometry,strict=True))
        items.sort(key=lambda i:-i[0])
        self.scores=np.array([i[0] for i in items])
        self.cluster=np.array([i[1] for i in items],dtype=int)
        self.cuts=np.array([i[2] for i in items])
        self.hits=np.array([i[3] for i in items],dtype=bool).reshape(-1,len(IOU_LEVELS))
        self.geometry=np.array([i[4] for i in items]).reshape(-1,5)
        self.kind=kind

    def metrics(self,counts=None,cut=None):
        if counts is None:
            counts=np.ones(len(self.flybys),dtype=int)
        windows=int(counts@self.windows)
        total=int(counts@self.truth)
        weight=counts[self.cluster]
        positive=weight>0
        w=weight[positive]
        hit=self.hits[positive]
        cum=(hit*w[:,None]).cumsum(0)
        ap=np.zeros(len(IOU_LEVELS))
        if total and len(w):
            precision=cum/w.cumsum()[:,None]
            envelope=np.maximum.accumulate(precision[::-1],axis=0)[::-1]
            for i,column in enumerate(cum.T):
                index=np.searchsorted(column/total,np.linspace(0,1,101))
                ap[i]=np.where(index<len(w),envelope[np.minimum(index,len(w)-1),i],0).mean()
        kept=self.scores[positive]>=(self.cuts[positive] if cut is None else cut)
        tp_mask=hit[:,0]&kept
        tp=int(w[tp_mask].sum())
        fp=int(w[kept].sum())-tp
        result=dict(ap50=float(ap[0]) if total else None,ap75=float(ap[5]) if total else None,
                    ap50_95=float(ap.mean()) if total else None,f1=2*tp/max(total+tp+fp,1),
                    precision=tp/max(tp+fp,1),recall=tp/max(total,1),fp_window=fp/max(windows,1),
                    tp=tp,fp=fp,objects=total,windows=windows)
        if self.kind=="ellipse":
            values=(np.average(self.geometry[positive][tp_mask],axis=0,weights=w[tp_mask]).tolist()
                    if tp else [None]*5)
            result.update(zip(GEOMETRY,values))
        return result


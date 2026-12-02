"""Train-free, eight-choice matched-versus-wrong-address feature measurement. No AIS input."""
from hashlib import sha256
import json
import numpy as np
from scipy.stats import rankdata

from geometry import HERE,DATA,CPI,DAYS,OFF,READ
MODES=("raw","iso_range_smooth","rotated_smooth")
LAYERS=("rd","opposite_rd","frequency_shift_rd")
X,Y=OFF.T/24
MASKS={"full":np.ones(len(X),dtype=bool),"center":(abs(X)<=1)&(abs(Y)<=1),"outer":(np.maximum(abs(X),abs(Y))>=3)}
for sx in (-1,1):
    for sy in (-1,1):
        choices=np.flatnonzero((X*sx>0)&(Y*sy>0))
        sorted_ids=choices[np.lexsort((Y[choices],X[choices],-((X[choices]**2)+(Y[choices]**2))))]
        flag=np.zeros(len(X),bool);flag[sorted_ids[:9]]=True
        MASKS[f"corner_{sx}_{sy}"]=flag

def features(rows,angles,mask,kind):
    x=rows[:,mask]
    if kind!="raw":
        coords=OFF[mask]
        dd=coords[:,None,:]-coords[None,:,:]
        a=np.einsum("ijk,nk->nij",dd,angles)
        tang=np.column_stack((angles[:,1],-angles[:,0]))
        b=np.einsum("ijk,nk->nij",dd,tang)
        ra,ta=(24.,72.) if kind=="iso_range_smooth" else (72.,24.)
        w=np.exp(-.5*((a/ra)**2+(b/ta)**2))
        w/=w.sum(axis=-1,keepdims=True)
        x=np.einsum("nij,nj->ni",w,x)
    ranks=rankdata(x,axis=1,method="average")-(x.shape[1]+1)/2
    norm=np.linalg.norm(ranks,axis=1,keepdims=True)
    return ranks/np.where(norm>0,norm,1)

def matrix(a,b,K):
    A=a.reshape(-1,K,a.shape[-1]);B=b.reshape(-1,K,b.shape[-1])
    return (A@B.transpose(0,2,1)).reshape(len(a),K)

def metrics(scores):
    n,K=scores.shape;rr=np.arange(n)%K
    correct=scores[np.arange(n),rr];delta=scores-correct[:,None]
    better=(delta>1e-12).sum(1);tie=(abs(delta)<=1e-12).sum(1)
    rank=1+better+(tie-1)/2
    return np.stack(((better==0)/tie,rank,1/rank,correct,(scores.sum(1)-correct)/(K-1)),axis=-1)

def collapse(values,flags=None):
    if flags is not None:values=values[flags]
    if not len(values):return {"n":0}
    hit,r,reciprocal,s,decoy=values.T
    return dict(n=len(hit),top1=float(hit.mean()),top1_count=float(hit.sum()),median_rank=float(np.median(r)),
                mrr=float(reciprocal.mean()),true_mean_similarity=float(s.mean()),wrong_mean_similarity=float(decoy.mean()))

def measure():
    meta=READ(HERE/"support.json");K=meta["K"]
    assert sha256((DATA/"paired.npz").read_bytes()).hexdigest()==meta["private_blind_archive_sha256"]
    stats={};all_metrics={};strength={}
    with np.load(DATA/"paired.npz") as src:
        for d in DAYS:
            angles=src[d+"_range_dir"];focus=src[d+"_64_focused"]
            strength[d]=np.percentile(focus,75,axis=1)-np.percentile(focus,25,axis=1)
            rich=strength[d]>=np.median(strength[d]);stats[d]={}
            # Same fixed image-contrast grouping for all representations.
            swapped=focus.copy();ids=(np.arange(len(focus))//K)*K+(np.arange(len(focus))+1)%K
            swapped[:,MASKS["center"]]=focus[ids][:,MASKS["center"]]
            for n in CPI:
                stats[d][n]={}
                for layer in LAYERS:
                    rd=src[f"{d}_{n}_{layer}"];stats[d][n][layer]={}
                    for mod in MODES:
                        buffers={}
                        for maskname,mask in MASKS.items():
                            a=features(focus,angles,mask,mod)
                            b=features(rd,angles,mask,mod)
                            buffers[maskname]=metrics(matrix(a,b,K))
                            if maskname=="full":
                                buffers["swap_center"]=metrics(matrix(features(swapped,angles,mask,mod),b,K))
                        buffers["corners_equal9"]=np.mean([v for k,v in buffers.items() if k.startswith("corner_")],axis=0)
                        report={}
                        for k,v in buffers.items():
                            if k.startswith("corner_"):continue
                            all_metrics[f"{d}_{n}_{layer}_{mod}_{k}"]=v
                            report[k]=collapse(v)
                            if k=="full":
                                report[k]["higher_focused_contrast"]=collapse(v,rich)
                                report[k]["lower_focused_contrast"]=collapse(v,~rich)
                        stats[d][n][layer][mod]=report
    np.savez_compressed(DATA/"retrieval_per_query.npz",**all_metrics,**{d+"_contrast":s for d,s in strength.items()})
    result=dict(K=K,uniform_chance=1/K,nominal_area_per_candidate_m2=216**2,
                number_identical_spatial_gallery_centers_both_days=meta["used"],groups_each_date=meta["groups"],
                angular_controls_share_masks=True,cases=stats,locations_and_scores_not_released=True,
                per_query_receipt=sha256((DATA/"retrieval_per_query.npz").read_bytes()).hexdigest())
    (HERE/"retrieval.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":measure()

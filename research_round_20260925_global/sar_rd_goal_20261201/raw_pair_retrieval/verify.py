"""Independent cosine-distance and rank checks, plus the additional coarser output grids."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from compare import CHECK,SEEDS,read,write,HERE,windows,support,transform,matches

def direct_vectors(x,mask,block):
    result=[]
    for r in range(0,32,block):
        for c in range(0,32,block):
            part=mask[r:r+block,c:c+block]
            if not part.any():continue
            assert part.all()
            result.append(x[:,r:r+block,c:c+block].astype("f8").mean(axis=(1,2)))
    return np.column_stack(result)

def scalar_hits(sim,labels):
    """Sort the eligible gallery for each query and handle exact ties explicitly."""
    rows=[]
    for i,cls in enumerate(labels):
        gallery=sim[i,labels==cls]
        if len(gallery)<2:continue
        order=np.sort(gallery)[::-1]
        top=order[0]
        rows.append((1/np.count_nonzero(order==top)) if sim[i,i]==top else 0.)
    return float(np.mean(rows))

def main(data):
    old=read(HERE/"retrieval.json")
    coarse={};qa={}
    for day in CHECK:
        z=windows(day);y=z["y"];nchecks=bad=0
        coarse[day]={}
        for key,mask in support().items():
            x=transform(z["rd"],mask);f=transform(z["focused"],mask)
            for size,name in ((1,"pixel_cosine"),(2,"block2_cosine"),(4,"block4_cosine"),(8,"output4x4"),(16,"output2x2")):
                if size>=8 and key!="full":continue
                q=direct_vectors(x,mask,size);g=direct_vectors(f,mask,size)
                cosine=1-cdist(q,g,metric="cosine")
                degenerate=~np.isfinite(cosine)
                bad+=int(degenerate.sum())
                cosine[degenerate]=0.
                direct=scalar_hits(cosine,y)
                if size>=8:
                    rec,_=matches(cosine,y)
                    assert rec["pooled"]["top1"]==direct
                    coarse[day][name]=rec
                else:
                    assert abs(direct-old[day][key][name]["pooled"]["top1"])<1e-12
                    nchecks+=1
        qa[day]=dict(support_scale_combinations_independently_checked=nchecks,
                     zero_norm_pair_visits=int(bad))
    write("coarse_grids.json",coarse);write("independent_checks.json",qa)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)


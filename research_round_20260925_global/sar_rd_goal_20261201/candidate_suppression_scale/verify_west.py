"""Validate frozen populations with spatial bins, and maximum matching by separate dense assignment."""
from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from assess_scale import HERE,OUT,DATA,base,reference,xyz,get,ARMS,write


def greedy(raw,radius):
    ranked=sorted(raw.tolist(),key=lambda row:(-row[0],row[1],row[2]))
    bins=defaultdict(list);ret=[]
    for s,r,c in ranked:
        i,j=math.floor(r/radius),math.floor(c/radius)
        neighbors=[p for x in (i-1,i,i+1) for y in (j-1,j,j+1) for p in bins.get((x,y),())]
        if any((a-r)**2+(b-c)**2<=radius**2 for a,b in neighbors):continue
        ret.append((s,r,c));bins[i,j].append((r,c))
    return np.array(ret)


def assignment(raw,ref,aff,inv):
    pos=np.array([p for _,p,_ in xyz(raw,inv,aff)])
    ships=np.array([p for k,p in ref if k=="ship"])
    # Stream each reference so memory is proportional to one candidate vector, then keep its admissible edges.
    adj=[]
    for s in ships:adj.append(np.where(np.einsum("ij,ij->i",pos-s,pos-s)<=200**2)[0])
    required=np.unique(np.concatenate(adj))
    index={j:i for i,j in enumerate(required)}
    cost=np.ones((len(adj),len(required)+len(adj)))
    for i,ids in enumerate(adj):
        for j in ids:cost[i,index[j]]=0.
    row,col=linear_sum_assignment(cost)
    return int((cost[row,col]==0).sum()),sum(len(p)==0 for p in adj)


def main():
    base.scan.geolibs()
    bounds=get(HERE/"west_africa.json")["geometry_vs_original_score_order_per_date"]
    early=get(HERE/"calibration.json")["ceilings_by_day"]
    counts=locks=verified=0;cases={}
    for day in (*base.EARLY,*base.LATER):
        scopes,aff,inv=reference(day)
        with np.load(OUT/(day+".npz")) as z:
            raw=z['before']
            b=greedy(raw,12)
            anchors={(r,c) for _,r,c in b}
            lowered=raw.copy()
            lowered[:,0]-=np.log(2)*np.asarray([(r,c) not in anchors for _,r,c in raw])
            checks=dict(hard240=b,hard120=greedy(raw,6),two_radius=greedy(lowered,6))
            for k,a in checks.items():
                assert np.array_equal(a,z[k]);counts+=len(a);verified+=1
            n_checks=0
            for name,(ref,_) in scopes.items():
                for k in ARMS:
                    want=(early[day] if day in base.EARLY else bounds[day][name])[k]
                    got=assignment(z[k],ref,aff,inv)
                    assert got==(want['max_one_to_one_ship_hits'],want['no_peak_within_200m'])
                    n_checks+=1;locks+=1
            cases[day]=n_checks
    write("west_verification.json",dict(ordered_output_arrays_verified=verified,output_rows_including_repeated_arms=counts,
          spatial_implementation="Independent integer grid bins vs cKDTree, inclusion at radius.",
          dense_assignment_vs_sparse_geometric_counts=locks,by_date=cases,
          public_outputs="No per-ship keys, scores, images, or locations."))


if __name__=="__main__":
    main()


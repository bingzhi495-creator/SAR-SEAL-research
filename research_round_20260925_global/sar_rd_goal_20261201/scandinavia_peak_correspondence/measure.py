"""Compare within-window cross-modal rank and spatial concordance for public historical sea observations."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATES=("20240403","20241026")
OFFSETS=np.array(((1440.,0.),(0.,1440.),(-1440.,0.),(0.,-1440.)))
CELLS=np.stack(np.mgrid[-2:3,-2:3],axis=-1).reshape(25,2)
VISIT=np.lexsort((CELLS[:,1],CELLS[:,0],np.sum(CELLS**2,axis=1)))

def read(path):
    return json.loads(path.read_bytes())

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def cohort(day):
    sys.path.insert(0,str(HERE.parent/"april_motion_diagnostic"))
    from cohort import read_real,old
    if day==DATES[0]:
        ref,sites,_,_=read_real()
        return ref,sites,read(ROOT/"denmark_rd_blind_search/blind_search.json"),ROOT/"denmark_iw3_repeat/private"
    ref,sites,_,_=old.read_historical()
    return ref,sites,read(ROOT/"october_independent_pass/domain.json"),DATA/"october_independent_pass/private"

class Tile:
    def __init__(self,path,expected):
        with np.load(path) as fields:
            mask=fields["mask"]
            self.xy=np.full((*mask.shape,2),np.nan)
            self.xy[mask]=fields["xy"]
            self.rd,self.focus=fields["power"],fields["reference"]
        v=mask&np.isfinite(self.rd)&np.isfinite(self.focus)&(self.rd>0)&(self.focus>0)
        kernel=np.ones((13,13),dtype=np.int16)
        kernel[4:9,4:9]=0
        count=ndimage.correlate(v.astype(np.int16),kernel,mode="constant")
        core=ndimage.binary_erosion(v,structure=np.ones((3,3)))&(count>=100)
        assert int(core.sum())==expected
        self.good=ndimage.binary_erosion(core,structure=np.ones((5,5)))
        self.rc=np.column_stack(np.nonzero(v))
        self.tree=cKDTree(self.xy[v])

    def window(self,point,avoid=None):
        dist,j=self.tree.query(point)
        if dist>100:
            return None
        r,c=self.rc[j]
        if not self.good[r,c]:
            return None
        rows,cols=(CELLS+[r,c]).T
        loc=self.xy[rows,cols]
        if avoid is not None and np.min(avoid.query(loc)[0])<=240:
            return None
        return self.rd[rows,cols],self.focus[rows,cols],loc


def max_cell(power):
    return int(VISIT[np.argmax(power[VISIT])])

def rank(window,index):
    value=window[index]
    return float(((window<value).sum()+.5*((window==value).sum()-1))/24)

def observe(windows):
    powers=[(max_cell(w[0]),max_cell(w[1])) for w in windows]
    vals=[]
    for i,w in enumerate(windows):
        a,b=powers[i]
        # Donor coordinates are local row/column offsets, never transferred ground positions.
        donors=[powers[j][1] for j in range(1,len(windows)) if j!=i]
        q=rank(w[0],b)
        null=np.mean([rank(w[0],t) for t in donors])
        vals.append(np.array([q,null,q-null,float(a==b),np.linalg.norm(w[2][a]-w[2][b]),
                       float((w[0]==w[0][a]).sum()>1),float((w[1]==w[1][b]).sum()>1)]))
    return vals[0],np.mean(vals[1:],axis=0)

def summarize(data):
    metrics=("focused_peak_rd_rank","donor_peak_rd_rank","matched_minus_donor_rank",
             "both_maxima_same_cell","distance_between_peak_centers_m","rd_maximum_tied","focus_maximum_tied")
    a=np.asarray(data)
    ans={}
    for j,metric in enumerate(metrics):
        obj,sea=a[:,:,j].T
        delta=obj-sea
        eps=1e-10
        ans[metric]=dict(object_mean=float(obj.mean()),neighbor_mean_of_ship_means=float(sea.mean()),
            difference_mean=float(delta.mean()),object_median=float(np.median(obj)),
            neighbor_median_of_ship_means=float(np.median(sea)),paired_positive=int((delta>eps).sum()),
            paired_tied=int((abs(delta)<=eps).sum()),paired_negative=int((delta< -eps).sum()))
    return ans

def run(day):
    ground,sites,manifest,cache=cohort(day)
    by_group=defaultdict(list)
    native={}
    for key,refs in ground.items():
        for group,p in refs.items():
            by_group[group].append(p)
    for key,rows in sites.items():
        pairs=[]
        for site in rows:
            at=site.project_delta(site.delta(site.en))
            pairs.append((site.group,at))
            by_group[site.group].append(at)
        native[key]=dict(pairs)
    known={g:cKDTree(v) for g,v in by_group.items()}
    tiles={}
    for g,info in zip(manifest["groups"],manifest["parts"]):
        assert info["group"]==g
        parts=[]
        for part in info["parts"]:
            n=part["searched_cells"]
            if n==0:
                continue
            suffix=f"{g}_12_{part['part']}" if day==DATES[0] else part["suffix"]
            parts.append((suffix,Tile(cache/str(g)/f"sea_{suffix}.npz",n)))
        tiles[g]=[t for _,t in sorted(parts,key=lambda v:v[0])]
    counts=Counter()
    ns=Counter()
    results=defaultdict(list)
    max_dist=0.
    for key,observations in ground.items():
        choices=native.get(key,{})
        if not choices:
            counts["unavailable_velocity"]+=1
            continue
        seen=False;picked=None
        for g,apparent in sorted(choices.items()):
            src=observations[g]
            for t in tiles[g]:
                w0,w1=t.window(src),t.window(apparent)
                if w0 is None or w1 is None:
                    continue
                seen=True
                panel=[[w0],[w1]]
                for step in OFFSETS:
                    twins=[t.window(p+step,known[g]) for p in (src,apparent)]
                    if all(w is not None for w in twins):
                        panel[0].append(twins[0]);panel[1].append(twins[1])
                if len(panel[0])>=3:
                    picked=panel
                    break
            if picked is not None:
                break
        if picked is None:
            counts["no_joint_25_cell_target_window" if not seen else "fewer_than_two_paired_backgrounds"]+=1
            continue
        counts["admitted"]+=1
        ns[len(picked[0])-1]+=1
        for label,panel in zip(("ground","apparent"),picked):
            results[label].append(observe(panel))
            for _,_,xy in panel:
                max_dist=max(max_dist,float(np.sqrt(((xy-xy[12])**2).sum(axis=1)).max()))
    assert sum(counts.values())==len(ground)
    size=counts["admitted"]
    assert size==len(results["ground"])==len(results["apparent"]) and size>0
    output=dict(date=day,registered_references=len(ground),reference_segment_contacts=sum(map(len,ground.values())),
        velocity_supported=sum(bool(v) for v in native.values()),enrolled=size,exclusions=counts,
        admitted_neighbor_directions_per_object={int(k):v for k,v in ns.items()},
        matched_background_windows_per_definition=sum(k*v for k,v in ns.items()),largest_window_radius_m=max_dist,
        results={k:summarize(v) for k,v in results.items()})
    for label,a in results.items():
        print(day,label,np.round(np.asarray(a).mean(axis=0)[:,:5],4).tolist(),flush=True)
    # The difference across coordinate definitions is paired on identical objects/groups/directions.
    contrast={}
    for role,row in (("object",0),("sea",1)):
        g=np.asarray(results["ground"])[:,row,:]
        a=np.asarray(results["apparent"])[:,row,:]
        diff=a-g
        contrast[role]=dict(average_change_in_correct_rank=float(diff[:,0].mean()),
                average_change_in_correct_minus_donor_rank=float(diff[:,2].mean()),
                increased_correct_minus_donor=int((diff[:,2]>1e-10).sum()),decreased_correct_minus_donor=int((diff[:,2]<-1e-10).sum()))
    output["apparent_minus_ground"]=contrast
    save(HERE/f"results_{day}.json",output)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("date",choices=DATES)
    run(parser.parse_args().date)


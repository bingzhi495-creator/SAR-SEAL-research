"""Same-collection, nonoverlapping phase histories. All signal and water inputs are local."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
PUB=HERE.parent;BASE=PUB.parent;DATA=BASE/HERE.name
PARENT=PUB/"newark_longer_cpi23"
OLD=BASE/PARENT.name
sys.path.insert(0,str(PARENT))
import blind as previous
from acquire import ROW,WINDOW,LOCK,READ
sys.path.insert(0,str(previous.ROOT/"denmark_rd_blind_search"))
from search import ring_sum,score_grid
CHANNELS=previous.water.CHANNELS
BLOCKS=("quarter1","quarter2","quarter3","quarter4")
MODES=("central64","parent256",*BLOCKS,"median4","second_highest4")

def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")

def physical(grid):
    by={};clocks={};full=sha256()
    for i,label in enumerate(BLOCKS):
        lo=i*64
        def fixed(src,base,meta,all_p,n):
            assert n==64
            range_start=WINDOW-96+lo
            raw=src.part(base+(range_start-WINDOW)*ROW,64*ROW)
            iq=np.frombuffer(raw,dtype=previous.sample.FORMATS[meta[4]]).reshape(64,-1,2)
            p={k:v[lo:lo+64] for k,v in all_p.items()}
            z=(iq[:,:,0].astype(float)+1j*iq[:,:,1].astype(float))*p.get("AmpSF",np.ones(64))[:,None]
            full.update(np.ascontiguousarray(z,"<c16"))
            return z,p,range_start
        with patch.object(previous,"DATA",DATA/label),patch.object(previous,"signal",fixed):
            clocks[label],by[label]=previous.analyze(grid,64)
    t=READ(PARENT/"timing.json")
    assert full.hexdigest()==t["256"]["measured_pulses_hash"]
    for label,n in (("central64","64"),("parent256","256")):
        clocks[label]=t[n]
        with np.load(OLD/n/"maps.npz") as z:by[label]={k:z[k] for k in CHANNELS}
    return by,clocks

def proposals(s,core,x,y):
    peak=core&(s>0)&(s==ndimage.maximum_filter(s,3,mode="constant",cval=-np.inf))
    rr,cc=np.nonzero(peak);coords=np.column_stack([x[peak],y[peak]]);scores=s[peak]
    tree=cKDTree(coords);keep=[];removed=set()
    for i in np.lexsort((cc,rr,-scores)):
        if i not in removed:
            keep.append(i);removed.update(tree.query_ball_point(coords[i],r=120.))
    all_peaks=np.column_stack([scores,coords])[keep]
    return all_peaks,len(rr)

def run():
    DATA.mkdir(exist_ok=True,parents=True)
    with np.load(previous.OLD/"plane_cache.npz") as z:grid={k:z[k] for k in z.files}
    maps,clocks=physical(grid)
    valid=grid["active"].copy()
    for fields in maps.values():
        for layer in fields.values():valid &= np.isfinite(layer)&(layer>0)
    with np.load(previous.OLD/"water_domain.npz") as z:
        wet=valid&z["water"];x=z["center_x"];y=z["center_y"];prior_core=z["scoreable"]
    count=ring_sum(wet.astype("i4"));core=wet&(count>=36)
    scores={key:{k:score_grid(field,wet,core,count) for k,field in d.items()} for key,d in maps.items()}
    scores["median4"]={};scores["second_highest4"]={}
    for k in CHANNELS:
        a=np.sort(np.stack([scores[lab][k][core] for lab in BLOCKS]),axis=0)
        assert np.isfinite(a).all()
        for agg,stat in (("median4",(a[1]+a[2])/2),("second_highest4",a[2])):
            score=np.full(core.shape,-np.inf)
            score[core]=stat;scores[agg][k]=score
        assert np.array_equal(scores["second_highest4"][k][core]>=4,(a>=4).sum(0)>=2)
    domain=dict(center_x=x,center_y=y,water=wet,scoreable=core)
    info={};old_same={}
    for label in MODES:
        dest=DATA/label;dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/"water_domain.npz",**domain)
        np.savez_compressed(dest/"scores.npz",**scores[label])
        rows={};num={};corr={}
        for k,v in scores[label].items():
            all_peaks,nraw=proposals(v,core,x,y)
            for setting,points in (("cap5",all_peaks[:5]),("cap20",all_peaks[:20]),("z4",all_peaks[all_peaks[:,0]>=4])):
                rows[f"{k}__{setting}"]=points
            num[k]={"local_maxima":nraw,"after_fixed_120m_deduplication":len(all_peaks),"cap5":len(all_peaks[:5]),"cap20":len(all_peaks[:20]),"z4":int((all_peaks[:,0]>=4).sum())}
            if k!="focused":corr[k]=float(spearmanr(v[core],scores[label]["focused"][core]).statistic)
        np.savez_compressed(dest/"water_blind.npz",**rows)
        digest=sha256((dest/"water_blind.npz").read_bytes()).hexdigest()
        rec=dict(frozen_no_labels=True,coordinate_projection="EPSG:32618",positions_sha256=digest,
                 n_water_centres_with_36_background=int(core.sum()),alarms=num)
        save(dest/"blind_summary.json",rec)
        info[label]=dict(positions_sha256=digest,alert_counts=num,common_water_score_spearman_vs_focused=corr)
        if label in ("central64","parent256"):
            oldn="64" if label=="central64" else "256"
            with np.load(OLD/oldn/"water_blind.npz") as prior:
                old_same[label]=all(np.array_equal(v,prior[k]) for k,v in rows.items())
    same_mask=np.array_equal(core,prior_core)
    if same_mask:assert all(old_same.values())
    save(HERE/"timing.json",clocks)
    save(HERE/"lock.json",dict(positions_locked_before_reference=True,modes=info,
       common_water_cells=int(wet.sum()),common_searchable_cells=int(core.sum()),original_searchable_cells=int(prior_core.sum()),
       same_mask_as_earlier=same_mask,prior_alert_arrays_identical=old_same,parent_256_complex_rows_reconstructed_in_order=True,
       acquired_new_source_bytes=0,compared_same_focused_image=True))
if __name__=="__main__":run()

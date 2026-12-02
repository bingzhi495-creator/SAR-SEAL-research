"""Check order statistics, native input windows, clocks, and the fixed-reference match table independently."""
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from blind_quarters import HERE,PUB,DATA,READ,BLOCKS,MODES,CHANNELS,previous
from acquire import layout,ROW
sys.path.insert(0,str(PUB/"newark_axis_tolerance"))
from eval_sources import source_refs,day_info,GEOD,FROM

def native_check(idx,label):
    source,meta,base,all_p=layout()
    ps={k:v[64*idx:64*idx+64] for k,v in all_p.items()}
    zraw=source.part(base+(64*idx-96)*ROW,64*ROW)
    raw=np.frombuffer(zraw,dtype=previous.sample.FORMATS[meta[4]]).reshape(64,-1,2)
    z=(raw[:,:,0].astype(float)+1j*raw[:,:,1].astype(float))*ps.get("AmpSF",np.ones(64))[:,None]
    audit=READ(HERE/"timing.json")[label]
    assert sha256(np.ascontiguousarray(z,"<c16")).hexdigest()==audit["measured_pulses_hash"]
    with np.load(DATA/label/"64/audit.npz") as a:
        delay=a["delay"];hz=a["hz"];fc=float(a["fc"]);expect=a["matched_power"]
    sign=meta[3];lo=max(ps["FX1"]);hi=min(ps["FX2"])
    first=np.maximum(np.ceil((lo-ps["SC0"])/ps["SCSS"]-1e-10).astype(int),0)
    ends=np.minimum(np.floor((hi-ps["SC0"])/ps["SCSS"]+1e-10).astype(int),z.shape[1]-1)
    m=int((ends-first+1).min())
    fast=np.zeros((64,len(delay)),complex)
    for i in range(64):
        col=first[i]+np.arange(m)
        fx=ps["SC0"][i]+col*ps["SCSS"][i]-fc
        fast[i]=np.exp(-sign*2j*np.pi*delay[:,None]*fx)@(z[i,col]*np.hanning(m)/np.sqrt(m))
    slow=ps["TxTime"]-ps["TxTime"][0]
    result=abs(np.exp(-2j*np.pi*hz[:,None]*slow)@(fast*np.hanning(64)[:,None])/8)**2
    error=float(np.max(abs(result-expect))/max(np.max(expect),1e-30))
    assert error<1.e-7
    return error

def gate(points,arms,rad):
    if len(points)*len(arms)==0:return 0
    ll=np.column_stack(FROM.transform(*arms[:,1:].T));a=len(ll);b=len(points)
    c=np.repeat(ll,b,axis=0);d=np.tile(points,(a,1))
    dist=GEOD.inv(*c.T,*d.T)[2].reshape(a,b)
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(dist<=rad),perm_type="column")>=0))

def main():
    lock=READ(HERE/"lock.json");expected=READ(HERE/"results.json")
    p=day_info("23");refs=source_refs(p)
    with np.load(DATA/"central64/water_domain.npz") as z:core=z["scoreable"]
    errors={}
    nums={}
    for i,lab in enumerate(BLOCKS):
        errors[lab]=native_check(i,lab)
        nums[lab]=READ(HERE/"timing.json")[lab]["first_index"]
    assert np.array_equal(np.diff(list(nums.values())),[64,64,64])
    for c in CHANNELS:
        all4=np.stack([np.load(DATA/k/"scores.npz")[c][core] for k in BLOCKS])
        max2=all4.sum(axis=0)-all4.max(axis=0)-all4.min(axis=0)
        with np.load(DATA/"median4/scores.npz") as z:median=z[c][core]
        assert np.allclose(max2/2,median,atol=3e-14,rtol=1e-13)
        with np.load(DATA/"second_highest4/scores.npz") as z:second=z[c][core]
        # The second-largest equals the maximum, over all six pairs, of the smaller entry.
        alternative=np.max([np.minimum(all4[i],all4[j]) for i in range(4) for j in range(i)],axis=0)
        assert np.array_equal(second,alternative) and np.array_equal(second>=4,(all4>=4).sum(axis=0)>=2)
    checked=0
    for method in MODES:
        f=DATA/method/"water_blind.npz"
        assert sha256(f.read_bytes()).hexdigest()==lock["modes"][method]["positions_sha256"]
        with np.load(f) as arms:
            for name,points in refs.items():
                for arm in arms.files:
                    for r in (20,50,120):
                        assert gate(points,arms[arm],r)==expected["matched_at_central_clock"][method][name][arm][str(r)]
                        checked+=1
    assert checked==2160
    out=dict(checked_nonoverlapping_windows=len(errors),raw_direct_sum_native_cells=4*9,
         direct_sum_max_relative_power_errors=errors,all_median_fields_verified=True,all_second_largest_fields_verified_by_pairwise_minima=True,
         scopes_bound_to_original_64_midpoint=True,independent_aggregate_counts=checked,unequal_counts=0)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
if __name__=="__main__":main()

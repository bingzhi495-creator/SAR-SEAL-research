"""Independent direct two-axis sum, chronological reference query and sparse matching."""
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from acquire import HERE,PUB,BASE,DATA,OLD,READ,ROW,WINDOW,layout
sys.path.insert(0,str(PUB/"newark_axis_tolerance"))
from eval_sources import day_info,source_refs,GEOD,FROM
from sample import C,FORMATS

def direct_check(n):
    src,meta,b,full=layout()
    lo=(256-n)//2
    p={k:v[lo:lo+n] for k,v in full.items()}
    start=WINDOW-(n-64)//2
    payload=src.part(b+(start-WINDOW)*ROW,n*ROW)
    raw=np.frombuffer(payload,dtype=FORMATS[meta[4]]).reshape(n,-1,2)
    samples=(raw[:,:,0].astype(float)+1j*raw[:,:,1].astype(float))*p.get("AmpSF",np.ones(n))[:,None]
    aq=READ(HERE/"timing.json")[str(n)]
    assert sha256(np.ascontiguousarray(samples,"<c16")).hexdigest()==aq["measured_pulses_hash"]
    # Re-evaluate three selected delay coordinates and three selected Doppler frequencies from original FX samples.
    with np.load(DATA/str(n)/"audit.npz") as buf:
        delays=buf["delay"];freq=buf["hz"];stored=buf["matched_power"];carrier=float(buf["fc"])
    lo_fx=max(p["FX1"]);hi_fx=min(p["FX2"]);ns=samples.shape[1];sign=meta[3]
    ids=np.maximum(np.ceil((lo_fx-p["SC0"])/p["SCSS"]-1.e-10).astype(int),0)
    high=np.minimum(np.floor((hi_fx-p["SC0"])/p["SCSS"]+1.e-10).astype(int),ns-1)
    m=int((high-ids+1).min())
    assert m==aq["physics"]["analyzed_frequency_samples"]
    fast_weights=np.hanning(m)/np.sqrt(m);slow_weights=np.hanning(n)/np.sqrt(n)
    intermediate=np.zeros((n,len(delays)),complex)
    for j in range(n):
        cols=ids[j]+np.arange(m)
        actual=p["SC0"][j]+cols*p["SCSS"][j]-carrier
        kernel=np.exp((-sign*2j*np.pi)*np.outer(delays,actual))
        intermediate[j]=kernel@(samples[j,cols]*fast_weights)
    actual_slow=p["TxTime"]-p["TxTime"][0]
    slow=np.exp(-2j*np.pi*freq[:,None]*actual_slow)
    direct=np.abs(slow@(intermediate*slow_weights[:,None]))**2
    error=float(np.max(abs(stored-direct))/max(np.max(stored),1e-30))
    assert error<1.e-7
    return dict(real_complex_pulses=n,true_input_digest_matches=True,native_power_cells_compared=int(stored.size),
                max_abs_power_error_normalized_by_largest_measured_cell=error)

def matching(ll,arr,r):
    if len(arr)*len(ll)==0:return 0
    candidates=np.column_stack(FROM.transform(arr[:,1],arr[:,2]))
    dist=[]
    for lon,lat in candidates:
        dist.append(GEOD.inv(np.full(len(ll),lon),np.full(len(ll),lat),*ll.T)[2])
    choices=maximum_bipartite_matching(csr_matrix(np.asarray(dist)<=r),perm_type="column")
    return int((choices>=0).sum())

def main():
    result=READ(HERE/"results.json");locks=READ(HERE/"lock.json");times=READ(HERE/"timing.json")
    ctx=day_info("23")
    checks=0;physical={}
    with np.load(OLD/"water_domain.npz") as grid:baseline=grid["scoreable"]
    for n in (64,128,256):
        name=str(n);record=result["windows"][name];folder=DATA/name
        assert sha256((folder/"water_blind.npz").read_bytes()).hexdigest()==locks["windows"][name]["positions_sha256"]
        with np.load(folder/"water_domain.npz") as z:assert np.array_equal(baseline,z["scoreable"])
        physical[name]=direct_check(n)
        context=dict(ctx,plane=dict(ctx["plane"],first_mid_last_transmit_utc=times[name]["first_mid_last_utc"]))
        refs=source_refs(context)
        with np.load(folder/"water_blind.npz") as z:
            for rule,pts in refs.items():
                assert len(pts)==record["reference"][rule]["searchable_and_charted"]
                for arm in z.files:
                    arr=z[arm]
                    assert len(arr)==record["alarm_counts"][arm] and np.all(np.diff(arr[:,0])<=0)
                    for r in (20,50,120):
                        assert matching(pts,arr,r)==record["matched"][rule][arm][str(r)]
                        checks+=1
    assert checks==810
    answer=dict(two_dimensional_direct_transform=physical,all_frozen_alarm_file_hashes_verified=True,
                independently_requeried_all_three_actual_window_clocks=True,
                independent_in_scope_references_and_maximum_matching_comparisons=checks,mismatched_counts=0)
    (HERE/"verification.json").write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":main()

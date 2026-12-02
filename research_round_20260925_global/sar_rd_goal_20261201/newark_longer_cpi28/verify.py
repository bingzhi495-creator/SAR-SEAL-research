"""Reconstruct selected RD powers by literal two-axis sums, and audit every association."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from unittest.mock import patch
import sys

import numpy as np
from pyproj import Transformer

from source import HERE,PUB,CACHE,OLD,LENGTHS,START,signals,READ,save

def spectral():
    iq,parameters,meta=signals()
    sign=meta[3]
    results={}
    for n in LENGTHS:
        folder=CACHE/f"n{n}"
        sl=slice(128-n//2,128+n//2);z=iq[sl]
        p={k:a[sl] for k,a in parameters.items()}
        d=float(p["SCSS"][0]); assert np.all(p["SCSS"]==d)
        f0=p["SC0"]; low=max(np.maximum(f0,p["FX1"]));high=min(np.minimum(f0+(z.shape[1]-1)*d,p["FX2"]))
        base=np.maximum(np.ceil((low-f0)/d-1e-10).astype(int),0)
        last=np.minimum(np.floor((high-f0)/d+1e-10).astype(int),z.shape[1]-1)
        m=int(min(last-base+1));fx=f0+base*d;carrier=float(np.median(fx))
        band=z[np.arange(n)[:,None],base[:,None]+np.arange(m)]
        tx=p["TxTime"]; t=tx-tx[0]; delta=np.diff(tx).mean()
        hz=1/(n*delta)
        freq=d*np.arange(m);fast_win=np.hanning(m)/np.sqrt(m)
        sw=np.hanning(n)/np.sqrt(n)
        with np.load(folder/"water_domain.npz") as f:r,c=np.nonzero(f["scoreable"])
        with np.load(folder/"plane.npz") as f:
            errs=[]
            for i in (len(r)//4,3*len(r)//4):
                rr,cc=r[i],c[i]; xyz=f["xyz"][rr,cc]
                path=sum(np.linalg.norm(p[k]-xyz,axis=1)-np.linalg.norm(p[k]-p["SRPPos"],axis=1) for k in ("TxPos","RcvPos"))
                tau=path/299792458.
                fdt=sign*carrier*np.dot(t-t.mean(),tau-tau.mean())/np.dot(t-t.mean(),t-t.mean())
                kc=tau.mean()*m*d; k0=int(np.floor(kc))
                rc=[]
                for k in (k0,k0+1):
                    delay=k/(m*d)
                    kernel=np.exp(-sign*2j*np.pi*delay*freq)*fast_win
                    rc.append((band@kernel)*np.exp(-sign*2j*np.pi*delay*(fx-carrier)))
                for key,freqidx in (("rd",fdt/hz),("opposite_rd",-fdt/hz),("frequency_shift_rd",fdt/hz+n//4)):
                    bin0=int(np.floor(freqidx));frac=freqidx-bin0
                    terms=[]
                    for j in (bin0,bin0+1):
                        wrapped=((j+n//2)%n-n//2)*hz
                        slow=np.exp(-2j*np.pi*wrapped*t)*sw
                        terms.append(sum(w*abs(np.dot(slow,vec))**2 for vec,w in zip(rc,(1-(kc-k0),kc-k0))))
                    value=(1-frac)*terms[0]+frac*terms[1]
                    computed=f[key][rr,cc]
                    errs.append(float(abs(value-computed)/max(abs(computed),1e-30)))
            assert max(errs)<5e-5,(n,max(errs))
        results[str(n)]={"direct_two_axis_projected_power_checks":len(errs),"maximum_relative_error":max(errs)}
    return results


def main():
    independent=spectral()
    hold=READ(HERE/"blind.json");reported=READ(HERE/"results.json")["windows"]
    assert hold["same_original_search_domain"]
    spec=spec_from_file_location("independent_jan28",PUB/"newark_jan28_search/verify.py")
    test=module_from_spec(spec);spec.loader.exec_module(test)
    forward=Transformer.from_crs(4326,32618,always_xy=True);inverse=Transformer.from_crs(32618,4326,always_xy=True)
    for n in LENGTHS:
        folder=CACHE/f"n{n}"; report=reported[str(n)]
        with np.load(folder/"water_domain.npz") as new,np.load(OLD/"water_domain.npz") as old:
            for key in old.files:np.testing.assert_array_equal(old[key],new[key])
        with patch.object(test.old,"LOCAL",OLD),patch.object(test.old,"METER",forward),patch.object(test.old,"INVERSE",inverse),patch.object(test,"HERE",folder):
            inside,area=test.old.masks()
            refs,rows=test.references(inside)
        tally=0;greedy_delta=0
        assert rows==7471001
        with np.load(folder/"water_blind.npz") as called:
            assert sha256((folder/"water_blind.npz").read_bytes()).hexdigest()==hold["windows"][str(n)]["positions_sha256"]
            for rule,entries in refs["short"].items():
                selected=[p for p,w,inside in entries if w and inside]
                assert len(selected)==report["reference"][rule]["charted_and_searched"]
                for arm in called.files:
                    expected=report["matched_one_to_one"][rule][arm]
                    exact,greedy=test.matching(called[arm],selected,inverse)
                    assert [expected[str(r)] for r in (20,50,120)]==exact
                    tally+=3;greedy_delta+=sum(a!=b for a,b in zip(greedy,exact))
        assert tally==270
        independent[str(n)].update(verified_associations=tally,greedy_count_differences=greedy_delta,
            official_daily_records_reviewed=rows,original_complete_domain_array_identical=True)
    save(HERE/"verification.json",dict(windows=independent,score_reproduction_scope="two deterministic measured sea cells per length; all published one-to-one reference counts",
                                         grouping_depends_on_previously_visible_development_dates=True))

if __name__=="__main__":main()


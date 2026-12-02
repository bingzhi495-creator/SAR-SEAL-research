"""Cross-check spatial peaks across disjoint measured Newark CPHD halves."""
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import json

import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
DAYS=("23","28")
ARMS=("true_phase","reverse_phase","incoherent")
CAPS=(5,10,20)
RADIUS=120.


def old_probe():
    path=HERE.parent/"echo_local_grid_probe"/"probe.py"
    spec=spec_from_file_location("local_materialized_probe",path)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank_values(a):
    assert len(a)>1
    return (rankdata(a,method="average")-1)/(len(a)-1)


def selected(values,distances,ids):
    return int(np.lexsort((ids,distances,np.negative(values)))[0])


def cross_score(first,second,xy,distances,ids):
    i=selected(first,distances,ids)
    j=selected(second,distances,ids)
    l0,l1=rank_values(first),rank_values(second)
    # Only the opposite half validates each selected location.
    forward=float(l1[i])
    backward=float(l0[j])
    consensus=selected(np.minimum(l0,l1),distances,ids)
    return forward,backward,float(np.linalg.norm(xy[i]-xy[j])),int(ids[consensus])


def subview(shared, records, section):
    # Keep identical fast-time range samples and carrier for both halves.
    compressed=shared["range_compressed"][section]
    t=np.asarray(records["TxTime"],float)
    dt=(t[-1]-t[0])/(len(t)-1)
    f=np.fft.fftshift(np.fft.fftfreq(len(t),dt))
    phase=np.exp(-2j*np.pi*f[:,None]*(t-t[0]))
    rd=np.abs(phase@(compressed*np.hanning(len(t))[:,None])/np.sqrt(len(t)))**2
    return dict(range_compressed=compressed,relative_range_m=shared["relative_range_m"],
                centered_carrier_hz=shared["centered_carrier_hz"],doppler_hz=f,power=rd)


def maps(probe,day,xyz):
    z,pvp,sign=probe.pulses(day)
    t=pvp["TxTime"]
    assert len(t)==256 and np.all(np.diff(t)>0)
    shared=probe.sample.calculate(sign,z,pvp)
    whole,whole_qa=probe.materialize(xyz,pvp,shared,sign)
    fields=[]
    evidence=[]
    for section in (slice(0,128),slice(128,256)):
        records={k:v[section] for k,v in pvp.items()}
        m,q=probe.materialize(xyz,records,subview(shared,records,section),sign)
        fields.append(m)
        evidence.append(q)
    return whole,*fields,dict(whole=whole_qa,halves=evidence,shared_fast_time=shared["aq"],
            temporal_overlap_pulses=0,gap_between_halves_ms=float(1000*(t[128]-t[127])))


def prepare(probe,day):
    ctx,anchors,original,xy,cells,_,xyz=probe.anchor_inputs(day)
    d2=((anchors[:,None,:]-xy[None,:,:])**2).sum(-1)
    subset=(d2<=RADIUS**2).any(axis=0)
    xy,cells,d2,xyz=xy[subset],cells[subset],d2[:,subset],xyz[subset]
    whole,a,b,qa=maps(probe,day,xyz)
    available=np.logical_and.reduce([np.all(np.isfinite(x)&(x>0),axis=1) for x in (whole,a,b)])
    spectra={name:[] for name in (*ARMS,"spatially_scrambled")}
    locations={name:[] for name in ARMS}
    full_loc=[]
    windows=[]
    for i,dist in enumerate(d2):
        valid=np.flatnonzero(available&(dist<=RADIUS**2))
        assert len(valid)>=8
        windows.append(len(valid))
        ids=cells[valid]
        for j,name in enumerate(ARMS):
            first,second=a[valid,j],b[valid,j]
            yes=cross_score(first,second,xy[valid],dist[valid],ids)
            spectra[name].append(yes[:3])
            locations[name].append(yes[3])
        generator=np.random.default_rng([6883,int(day),i])
        none=cross_score(a[valid,0],generator.permutation(b[valid,0]),xy[valid],dist[valid],ids)
        spectra["spatially_scrambled"].append(none[:3])
        full_loc.append(ids[selected(whole[valid,0],dist[valid],ids)])
    def materialized(indices):
        point=np.asarray(indices)
        pos=np.searchsorted(cells,point)
        np.testing.assert_array_equal(cells[pos],point)
        return xy[pos]
    all_locations={n:materialized(x) for n,x in locations.items()}
    all_locations["full_256_phase"]=materialized(full_loc)
    all_locations["original"]=anchors
    combined={k:np.array(v) for k,v in spectra.items()}
    audit=dict(physical=qa,common_supported_grid_cells=int(available.sum()),
               planned_grid_cells=len(cells),windows=len(windows),
               window_grid_count_min=int(min(windows)),window_grid_count_max=int(max(windows)))
    assert np.isin(original,cells[available]).all()
    return ctx,anchors,combined,all_locations,audit


def evaluate(probe,day,plan):
    ctx,anchors,signals,locations,audit=plan
    ctx,_,_=probe.route.water_domain(probe.prior,ctx)
    refs=probe.prior.source_refs(ctx)
    ranks={k:np.argsort(-v[:,:2].mean(axis=1),kind="stable") for k,v in signals.items()}
    ranks["original"]=np.arange(len(anchors))
    ranks_all={}
    shifts_all={}
    exposure={}
    for key in ("bracket60","bracket120"):
        truth=refs[key]
        exposure[key]=len(truth)
        ranks_all[key]={name:{str(n):probe.score(truth,anchors[order[:n]]) for n in CAPS}
                  for name,order in ranks.items()}
        shifts_all[key]={name:dict(count=len(positions),match=probe.score(truth,positions),
                        changed_positions=int(np.any(anchors!=positions,axis=1).sum()))
                        for name,positions in locations.items()}
    old=(probe.prior.READ(HERE.parent/"newark_january_complete/results.json")["short_aperture_matches"]
         if day=="23" else probe.prior.READ(HERE.parent/"newark_jan28_search/results.json")["matched_one_to_one"])
    assert all(ranks_all[k]["original"]["20"]==old[k]["rd__cap20"] for k in exposure)
    report={name:dict(median_forward_percentile=float(np.median(v[:,0])),
            median_backward_percentile=float(np.median(v[:,1])),
            median_mean_percentile=float(np.median(v[:,:2].mean(axis=1))),
            both_in_top_quartile=int((v[:,:2]>=.75).all(axis=1).sum()),
            median_peak_separation_m=float(np.median(v[:,2])),
            peak_separation_at_most_24m=int((v[:,2]<=24.+1e-6).sum())) for name,v in signals.items()}
    return dict(audit=audit,reference_count=exposure,transfer=report,
                fixed_anchor_rank=ranks_all,fixed_count_local_position=shifts_all)


def main():
    probe=old_probe()
    staged={day:prepare(probe,day) for day in DAYS}
    result={day:evaluate(probe,day,x) for day,x in staged.items()}
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for day,r in result.items():
        print(day,r["audit"]["common_supported_grid_cells"],r["transfer"],
              {k:[v[str(n)]["120"] for n in CAPS] for k,v in r["fixed_anchor_rank"]["bracket60"].items()},
              {k:v["match"] for k,v in r["fixed_count_local_position"]["bracket60"].items()},flush=True)


if __name__=="__main__":
    main()

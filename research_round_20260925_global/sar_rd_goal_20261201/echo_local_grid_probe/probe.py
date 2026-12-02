"""Materialize CPHD phase power only inside previously selected Newark RD windows."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
import shapely


HERE = Path(__file__).resolve().parent
PUB = HERE.parent
PROJECT = Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path.insert(0, str(PROJECT/"denmark_sar_teacher/private/geodeps"))


def module(name, rel):
    desc = importlib.util.spec_from_file_location(name, PUB/rel)
    target = importlib.util.module_from_spec(desc)
    desc.loader.exec_module(target)
    return target


prior = module("prior_ranking", "newark_local_range_rerank/experiment.py")
route = module("prior_geometry", "newark_route_footprint/route.py")
sys.path.insert(0, str(PUB/"phase_history_rd"))
import plane
import sample


RADII=(120, 240)
DAYS=("23", "28")
COUNT=20
GATES=(20, 50, 120)


def pulses(day):
    if day == "28":
        src28=module("jan28_source_local", "newark_longer_cpi28/source.py")
        out,pvp,meta=src28.signals()
    else:
        sys.path.insert(0, str(PUB/"newark_longer_cpi23"))
        import acquire
        reader,meta,center,pvp=acquire.layout()
        raw=reader.part(center-96*acquire.ROW,256*acquire.ROW)
        iq=np.frombuffer(raw,dtype=sample.FORMATS[meta[4]]).reshape(256,-1,2)
        out=(iq[:,:,0].astype(float)+1j*iq[:,:,1].astype(float))*pvp.get("AmpSF",np.ones(256))[:,None]
    assert out.shape[0]==256 and np.isfinite(out).all()
    return out,pvp,meta[3]


def materialize(points, pvp, transformed, sign):
    clock=pvp["TxTime"]
    tx, rx, ref=(pvp[k] for k in ("TxPos","RcvPos","SRPPos"))
    stored=transformed["range_compressed"]
    carrier=transformed["centered_carrier_hz"]
    bins=2*transformed["relative_range_m"]/sample.C
    d0,step=bins[0],bins[1]-bins[0]
    k=np.arange(len(clock))
    reference=np.linalg.norm(tx-ref,axis=1)+np.linalg.norm(rx-ref,axis=1)
    win=np.hanning(len(clock))
    pow_norm=(win**2).sum()
    layers={}
    for off in range(0,len(points),256):
        xyz=points[off:off+256,None,:]
        delay=(np.linalg.norm(tx-xyz,axis=-1)+np.linalg.norm(rx-xyz,axis=-1)-reference)/sample.C
        index=(delay-d0)/step
        base=np.floor(index).astype(int)
        supported=np.all((base>=0)&(base<stored.shape[1]-1),axis=1)
        lower=base[supported]
        frac=index[supported]-lower
        values=(1-frac)*stored[k,lower]+frac*stored[k,lower+1]
        phase=np.exp(-sign*2j*np.pi*carrier*delay[supported])
        signs=(np.abs((values*phase)@win)**2, np.abs((values*phase.conj())@win)**2,
               np.abs(values)**2@(win**2))
        layers[off]=np.full((len(xyz),3),np.nan)
        layers[off][supported]=np.column_stack(signs)/pow_norm

    layers=np.concatenate(list(layers.values()))
    checked=np.flatnonzero(np.isfinite(layers[:,0]))
    qa=checked[np.linspace(0,len(checked)-1,min(12,len(checked)),dtype=int)]
    compare=plane.transfer(points[qa],pvp,transformed,sign)
    assert np.all(compare["valid"])
    errors={}
    for col,key in enumerate(("short_aperture","inverse_phase_aperture")):
        old=compare[key]/pow_norm
        err=float(np.max(abs(layers[qa,col]-old))/max(old.max(),1e-30))
        assert err<1e-7
        errors[key]=err

    # Separate scalar interpolator for the noncoherent comparison.
    point=points[qa[-1]]
    delay=np.array([(np.linalg.norm(a-point)+np.linalg.norm(b-point)-vr)/sample.C
                    for a,b,vr in zip(tx,rx,reference)])
    val=np.array([np.interp(d,bins,t.real)+1j*np.interp(d,bins,t.imag) for d,t in zip(delay,stored)])
    old=float(np.sum(np.abs(val*win)**2)/pow_norm)
    err=abs(old-layers[qa[-1],2])/max(old,1e-30)
    assert err<1e-7
    errors["noncoherent"]=err
    info=dict(window_pulses=len(clock),actual_span_ms=float(np.ptp(clock)*1000),calculated_points=len(points),
              points_with_physical_support=len(checked),checked_phase_values=2*len(qa),checked_noncoherent_values=1,
              independent_max_relative_error=errors)
    return layers,info


def anchor_inputs(day):
    ctx,arrays=prior.grid_for_day(day)
    x,y,wet,core,power,receipt=arrays
    ring=prior.ring_sum(wet.astype("i4"))
    assert np.array_equal(core,wet&(ring>=36))
    score=prior.score_grid(power,wet,core,ring)
    peak=core&(score>0)&(score==ndimage.maximum_filter(score,3,mode="constant",cval=-np.inf))
    rr,cc=np.nonzero(peak)
    xy=np.column_stack((x[peak],y[peak]))
    order=np.lexsort((cc,rr,-score[peak]))
    index=prior.greedy(order,xy)
    assert np.array_equal(index,prior.independent_greedy(order,xy))
    assert len(index)==receipt["alarms"]["rd"]["after_fixed_120m_deduplication"]
    anchor=xy[index[:COUNT]]
    assert len(anchor)==COUNT
    with np.load(prior.BASE/ctx["search"]/"water_blind.npz",allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["rd__cap20"][:,1:],anchor,rtol=0,atol=2e-8)
    rc=np.ravel_multi_index((rr[index[:COUNT]],cc[index[:COUNT]]),core.shape)
    all_xy=np.column_stack((x.ravel(),y.ravel()))
    local=np.unique(np.concatenate(cKDTree(anchor).query_ball_tree(cKDTree(all_xy),max(RADII))))
    local=local[core.ravel()[local]]
    assert np.isin(rc,local).all()
    with np.load(prior.BASE/ctx["search"]/"plane_cache.npz",allow_pickle=False) as cache:
        xyz=cache["xyz"].reshape(-1,3)[local]
    return ctx,anchor,rc,all_xy[local],local,power.ravel()[local],xyz


def select_positions(anchor, anchor_rc, xy, cells, rings, physical, field):
    picked=[]
    for i in range(len(anchor)):
        rows=np.flatnonzero(rings[i]&physical)
        if not len(rows):
            picked.append(anchor_rc[i])
            continue
        sq=np.sum((xy[rows]-anchor[i])**2,axis=1)
        order=np.lexsort((cells[rows],sq,-field[rows]))
        j=rows[order[0]]
        picked.append(cells[j])
        assert field[j]==field[rows].max()
    return np.asarray(picked)


def prepare(day):
    ctx,anchor,rc,xy,cells,rd,xyz=anchor_inputs(day)
    pulses_i,meta,sign=pulses(day)
    maps={"rd_local":rd}
    qa={}
    for n in (64,256):
        i=(256-n)//2
        window=slice(i,i+n)
        params={k:arr[window] for k,arr in meta.items()}
        spectrum=sample.calculate(sign,pulses_i[window],params)
        values,info=materialize(xyz,params,spectrum,sign)
        qa[str(n)]=info
        maps[f"coherent{n}"]=values[:,0]
        if n==256:
            maps["reverse256"]=values[:,1]
            maps["noncoherent256"]=values[:,2]
    physical=np.logical_and.reduce([np.isfinite(a)&(a>0) for a in maps.values()])
    rows={}
    sq=np.sum((anchor[:,None]-xy[None,:])**2,axis=-1)
    for radius in RADII:
        rings=sq<=radius**2
        planned=np.any(rings,axis=0)
        supported=rings&physical
        picks={name:select_positions(anchor,rc,xy,cells,rings,physical,power) for name,power in maps.items()}
        picks["original"]=rc
        indices={name:np.searchsorted(cells,idx) for name,idx in picks.items()}
        for name,idx in picks.items():
            np.testing.assert_array_equal(cells[indices[name]],idx)
            assert len(idx)==COUNT
        arms={name:xy[idx] for name,idx in indices.items()}
        rows[radius]=dict(planned=planned,supported=supported,arms=arms,cells=cells,
                          local=xy,positions_changed={k:int(np.count_nonzero(v!=rc)) for k,v in picks.items()},
                          covered_windows=int(supported.any(axis=1).sum()))
    return ctx,anchor,qa,rows


def distances(refs, xy):
    ll=np.column_stack(prior.FROM.transform(*xy.T))
    shape=(len(refs),len(ll))
    a,b=(np.broadcast_to(v[:,None],shape) for v in refs.T)
    u,v=(np.broadcast_to(q[None,:],shape) for q in ll.T)
    return prior.GEOD.inv(a,b,u,v)[2]


def matching(edges):
    if not edges.size:
        return 0
    return int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(edges),perm_type="column")>=0))


def score(ref, points):
    d=distances(ref,points)
    checks={str(k):matching(d<=k) for k in GATES}
    assert checks==prior.match(ref,points)
    return checks


def evaluate(day, plan):
    ctx,anchors,qa,rows=plan
    ctx,water,area=route.water_domain(prior,ctx)
    refs=prior.source_refs(ctx)
    if day=="23":
        old=prior.READ(PUB/"newark_january_complete/results.json")["short_aperture_matches"]
    else:
        old=prior.READ(PUB/"newark_jan28_search/results.json")["matched_one_to_one"]
    by_radius={}
    for r,v in rows.items():
        xy=v["local"]
        union=np.any(v["supported"],axis=0)
        routed=route.Route(anchors,r,water,lambda g:route.area_fn(prior,g))
        disks=routed.geometry(COUNT)
        footprint=routed.area(COUNT)
        summary={}
        for rule in ("bracket60","bracket120"):
            ref=refs[rule]
            refxy=np.column_stack(prior.TO.transform(*ref.T))
            center=int(shapely.covers(disks,shapely.points(refxy)).sum())
            within=distances(ref,xy)
            oracle={str(k):matching(np.asarray([(within[:,s]<=k).any(1) for s in v["supported"]]).T)
                    for k in GATES}
            matches={}
            original_ranges=distances(ref,anchors)
            for name,loc in v["arms"].items():
                optimized=score(ref,loc)
                if len(ref):
                    current_ranges=distances(ref,loc)
                    reachable={}
                    for k in GATES:
                        before=(original_ranges<=k).any(axis=1)
                        after=(current_ranges<=k).any(axis=1)
                        reachable[str(k)]=dict(newly_reached=int((after&~before).sum()),
                                               no_longer_reached=int((before&~after).sum()))
                assert all(optimized[k]<=oracle[k] for k in oracle) or np.any(~v["supported"].any(axis=1))
                kept=prior.independent_greedy(np.arange(len(loc)),loc)
                matches[name]=dict(fixed_20=optimized, after_spatial_NMS=score(ref,loc[kept]),
                                   after_spatial_NMS_count=len(kept),unique_grid_outputs=len(np.unique(loc,axis=0)),
                                   reach_change_at_each_gate_m=reachable if len(ref) else None)
            assert matches["original"]["fixed_20"]==old[rule]["rd__cap20"]
            summary[rule]=dict(reference_count=len(ref),reference_centers_inside_windows=center,
                              one_per_window_geometric_upper=oracle,arms=matches)
        by_radius[str(r)]=dict(physical_point_union=int(union.sum()),planned_core_point_union=int(v["planned"].sum()),
                              windows_with_complete_point=v["covered_windows"],route_area_km2=footprint,
                              route_exposure_fraction=footprint/area,positions_changed=v["positions_changed"],results=summary)
    return dict(fixed_original_windows=COUNT, full_charted_exposure_km2=area,
                physical_sums=qa, by_radius=by_radius)


def main():
    locked={day:prepare(day) for day in DAYS}
    result={day:evaluate(day,plan) for day,plan in locked.items()}
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for day,body in result.items():
        for radius,r in body["by_radius"].items():
            print(day,radius,r["physical_point_union"],r["results"]["bracket60"],flush=True)


if __name__=="__main__":
    main()

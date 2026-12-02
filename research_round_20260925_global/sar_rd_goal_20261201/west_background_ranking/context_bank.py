"""Read locally normalized background power from measured native radar apertures."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_soft_focus_ranking"))
from bank import INCOHERENT, PHASE, dump, gate_source, native

RINGS_M = (240, 420)
POINTS_PER_RING = 16
MIN_RING = 6
NEAR = native.phase.CORE + native.phase.RING
CORE_N = len(native.phase.CORE)
NEAR_N = len(NEAR)
ANGLES = 2. * np.pi * np.arange(POINTS_PER_RING) / POINTS_PER_RING
DIRECTION = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
OFFSETS = np.concatenate((np.asarray(NEAR), *(np.rint(DIRECTION * r / 20).astype(int) for r in RINGS_M)))
GROUPS = tuple(slice(NEAR_N+i*POINTS_PER_RING,NEAR_N+(i+1)*POINTS_PER_RING) for i, _ in enumerate(RINGS_M))


def water_region(day):
    if day == "20200724":
        from train_scan import scan
        return scan.geometry(day)[3]
    from grid import common
    return common(day)[2]


def chamber(day, calls, supported, *, read_strength=native.phase.strength,
            output_count=len(native.phase.ARMS)):
    import shapely

    sys.path.insert(0, str(PUBLIC / "west_complete_rd_fallback"))
    from extract_native import choose_native_crops, physical_locations, radar
    sys.path.insert(0, str(PUBLIC / "local_focus_kernel_feasibility"))
    import footprint as kernel

    locations = calls[:, 1:].astype(int)
    anchors = np.flatnonzero(supported)
    catalogue, _ = radar.raw_paths(day)
    fits, parameters = choose_native_crops(day, locations[anchors], catalogue)
    xy = (locations[anchors, None, :] + OFFSETS).reshape(-1, 2)
    _, lon, lat, _ = physical_locations(day, xy)
    sea = shapely.intersects_xy(water_region(day), lon, lat).reshape(len(anchors), len(OFFSETS))
    lon,lat = (v.reshape(len(anchors),len(OFFSETS)) for v in (lon,lat))
    pieces = defaultdict(list)
    beams = np.full(len(calls), -1, dtype=int)
    assert len(fits) == len(anchors)
    for index, (chip, center, length, _, _) in fits.items():
        i=anchors[index]
        assert length == 256
        params = parameters[chip]
        geo = params[1][0]
        row, col = radar.inverse_bilinear(geo, lat[index], lon[index])
        t = np.rint(geo.pulse(row) + .5).astype(int)
        np.testing.assert_allclose([t[0], row[0], col[0]], center, atol=1e-9, rtol=0)
        good, nominal = radar.window_support(params,t,row,col,catalogue[chip][1])
        spatial = (row>=0)&(col>=0)&(row<=511)&(col<=511)
        measured = good[:, -1] & spatial
        assert measured[:NEAR_N].all()
        measured[NEAR_N:] &= sea[index, NEAR_N:]
        beams[i]=catalogue[chip][0]
        pieces[chip].append((i, np.column_stack((t,row,col)), measured, nominal[:,-1]))
    heat = np.full((len(calls),2,len(OFFSETS),output_count), np.nan)
    nominal = np.zeros((len(calls),len(OFFSETS)),bool)
    for chip, group in pieces.items():
        _,_,vv,vh,_ = catalogue[chip]
        idx,coords,valid,in_nominal=(np.stack(x) for x in zip(*group,strict=True))
        traces=coords[valid]
        nominal[idx]=valid & in_nominal
        for band,(path, prm) in enumerate(zip((vv,vh),parameters[chip],strict=True)):
            raw = np.load(path,mmap_mode="r",allow_pickle=False)
            values = []
            for first in range(0,len(traces),256):
                block, error = read_strength(raw,traces[first:first+256],prm,radar,kernel)
                assert error<1e-8
                values.append(block)
            sub=heat[idx,band]
            sub[valid]=np.concatenate(values)
            heat[idx,band]=sub
    return heat, nominal, beams


def summarize(day,calls,x,support):
    if day == "20200719":
        return (np.zeros((len(calls),6)),np.zeros(len(calls),bool),np.full(len(calls),-1,dtype=int),
                dict(near_rechecked=0, complete_outer=0, outer_nominal=0))
    heat, nominal, beams = chamber(day, calls, support)
    for record,origin in zip(heat[support,:,:NEAR_N],x[support],strict=True):
        repeated = native.phase.numerical_contrasts(record).mean(axis=0)
        np.testing.assert_allclose(repeated,origin,atol=1e-10,rtol=0.)
    using=heat[:,:,:,[PHASE,INCOHERENT]]
    finite=(np.isfinite(using)&(using>0)).all((1,3))
    features=np.zeros((len(calls),6))
    coverage=np.stack([finite[:,group].sum(1) for group in GROUPS],axis=1)
    keep=support & (coverage>=MIN_RING).all(1)
    nominal_counts=np.stack([(finite[:,g]&nominal[:,g]).sum(1) for g in GROUPS],axis=1)
    for i in np.flatnonzero(keep):
        safe=np.where(finite[i][None,:,None],using[i],np.nan)
        power=10. * np.log10(safe)
        inner=power[:,:CORE_N].max(1)
        near=np.quantile(power[:,CORE_N:NEAR_N],.9,axis=1)
        far=np.mean([np.nanquantile(power[:,group],.9,axis=1) for group in GROUPS],axis=0)
        delta=(inner-far).mean(0)
        features[i]=(delta[0],delta[1],float((far-near).mean(0)[0]),
                     float(coverage[i].mean()/POINTS_PER_RING),*far.mean(0))
    assert np.isfinite(features).all()
    info=dict(near_rechecked=int(support.sum()),complete_outer=int(keep.sum()),
              outer_nominal=int((keep&(nominal_counts>=MIN_RING).all(1)).sum()),
              joint_ring_tracks=[int(coverage[support,k].sum()) for k,_ in enumerate(RINGS_M)])
    return features,keep,beams,info


def packed(entry,day,scope,data,route,phase_cut):
    rd,_,_,_,_,x,support,_,_,_=entry
    accept=(~support)|(x[:,PHASE]>=phase_cut)
    rd,x,support=rd[accept],x[accept],support[accept]
    columns,usable,beams,receipt=summarize(day,rd,x,support)
    return dict(calls=rd,x=x,support=support,fit_avail=usable,features=columns,
                beams=beams,tight=rd[:,0]>=route["compact"],receipt=receipt)


def measure(data,project):
    scorer,old,route,_=native.prepare(data,project)
    prior=native.get(PUBLIC/"echo_native_confirmation"/"calibration.json")
    cut=gate_source()(data,project,scorer,old,route,prior)
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    days={}
    for day in native.DAYS:
        _,values=next(native.mask_banks(day,data))
        each=packed(native.raw_entry(day,values,route,True),day,"full",data,route,cut)
        report=each.pop("receipt")
        np.savez_compressed(cache/f"{day}_rows.npz",**each)
        report["post_phase_calls"]=len(each["calls"])
        report["compact_complete_outer"]=int((each["tight"]&each["fit_avail"]).sum())
        days[day]=report
        print(day,report,flush=True)
    dump(HERE/"bank_receipt.json",dict(days=days,nominal_coverage_reported_separately=True,
                                         formal_confirmation_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    args=parser.parse_args()
    measure(args.data,args.project)

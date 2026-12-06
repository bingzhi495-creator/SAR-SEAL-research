"""Compare fixed-window Norwegian water area and prior-array RD opportunities without scoring echoes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BLIND = BASE/"norway_06685c_blind_OS_CFAR"
AREA = BASE/"norway_06685c_focused_clock_water"
HYDRO = BASE/"norway_06685c_hydrographic_echo_transfer"
OLD = BASE/"norway_06685c_fixed_AIS_echo_response"
N = 64
SCALE = 250
CELL_KM2 = SCALE**2/1e6
NR = 20313


def sha(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    target = HERE/name
    b = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if target.exists() and target.read_bytes()!=b:
        raise ValueError("Changed immutable receipt")
    if not target.exists():
        target.write_bytes(b)
    return sha(b)


def physical_support(study, geo, prod, starts, lon, lat, z):
    clock, axes, steer, widths, guard, _, _ = geo["aperture"]
    wanted = {k:steer[k] for k in ("focus","code")}
    lo, hi = widths[6]
    result = {k:np.empty(len(z),dtype=bool) for k in ("range_phase","focus","code")}
    for begin in range(0,len(z),176):
        ids = np.arange(begin,min(begin+176,len(z)))
        xyz = lambda h: study["GEO"].xyz(lon[ids],lat[ids],h)
        range_ok, phase, a, b = study["span"](ids,starts,xyz,z,prod["orbit"],clock,axes,wanted,prod["carrier"],guard)
        result["range_phase"][ids] = range_ok & (phase>=.5)
        for clock_name in wanted:
            result[clock_name][ids] = result["range_phase"][ids] & (a[clock_name]>=lo+.05) & (b[clock_name]<=hi-.05)
    result["both_clock_families"] = result["focus"] & result["code"]
    return result


def corner_height(study, hydro, datum, gauges, geo, cells, starts, clock_epoch):
    x = cells[:,0,None]*SCALE + np.array([0,0,SCALE,SCALE])
    y = cells[:,1,None]*SCALE + np.array([0,SCALE,0,SCALE])
    lon,lat = study["INVERSE"].transform(x,y)
    t = clock_epoch + (geo["times"][starts]+geo["times"][starts+N-1])/2
    egm = study["CORE"]["altitude"](geo["heights"],lon,lat)
    href = datum.transform(lon,lat,np.zeros_like(lon),errcheck=True)[2]
    station_levels = []
    weights = []
    for station in hydro["GAUGES"]:
        (gx,gy), raw = gauges[station]
        epochs,obs = np.asarray(raw).T
        if t.min()<epochs[2] or t.max()>epochs[3]:
            raise ValueError("Some actual fixed windows are outside both-sided water-level observations")
        d = hydro["GEODESIC"].inv(np.zeros_like(lon)+gx,np.zeros_like(lat)+gy,lon,lat)[2]
        weights.append(1/np.maximum(1,d)**2)
        station_levels.append(np.interp(t,epochs,obs)[:,None])
    tide = (np.asarray(station_levels)*weights).sum(axis=0)/np.sum(weights,axis=0)
    alt = href+tide
    if not np.all(np.isfinite(alt)) or alt.min()<15 or alt.max()>40:
        raise ValueError("At least one prelocked cell lacks a finite physical marine transformation")
    return lon,lat,egm,alt,tide


def bands(a):
    return (np.arange(N)[None,:]-a[:,2,None])%N <= (a[:,3]-a[:,2])[:,None]


def confirm_bounds(a, guard):
    if np.any(a[:,0]-guard<0) or np.any(a[:,1]+guard>=NR) or (
            np.any(a[:,0]>a[:,1]) or np.any(a[:,2]>a[:,3]) or np.any(a[:,3]-a[:,2]+1>=N)):
        raise ValueError("Same drawn rectangle would exceed already verified measured array or its guards")


def count_rectangles(a):
    return int(((a[:,1]-a[:,0]+1)*(a[:,3]-a[:,2]+1)).sum())


def common_rectangles(a,b):
    width = np.maximum(0,np.minimum(a[:,1],b[:,1])-np.maximum(a[:,0],b[:,0])+1)
    return int((width*(bands(a)&bands(b)).sum(axis=1)).sum())


def union_mask(a):
    mask = np.zeros((N,NR),dtype=bool)
    for low,hi,f0,f1 in a:
        mask[np.arange(f0,f1+1)%N,low:hi+1] = True
    return mask


def opportunity(starts,old_cells,new_cells,xyz_old,xyz_new,tx,detect,prod,origins,receive,prior):
    keys = ("old_cell_RD", "new_cell_RD", "intersection_per_cell_RD",
            "old_distinct_RD", "new_distinct_RD", "intersection_distinct_RD")
    counts = dict.fromkeys(keys,0)
    new_count = 0
    orig_distinct = 0
    orig_cell_trials = 0
    for start in np.unique(starts):
        select = starts==start
        same = new_cells[select]
        time = tx[start:start+N]
        a,b = (detect["rectangles"](x[select],time,prod["orbit"],origins,1/receive["pri"],prod["carrier"])
               for x in (xyz_old,xyz_new))
        guard = int(max(detect["RSH"]))
        confirm_bounds(a,guard)
        confirm_bounds(b[same],guard)
        orig_distinct += int(union_mask(a).sum())
        orig_cell_trials += count_rectangles(a)
        new_count += int(same.sum())
        if not np.any(same):
            continue
        aa,bb = a[same],b[same]
        ma,mb = union_mask(aa),union_mask(bb)
        fixed = (count_rectangles(aa),count_rectangles(bb),common_rectangles(aa,bb),
                 int(ma.sum()),int(mb.sum()),int((ma&mb).sum()))
        for name,value in zip(keys,fixed):
            counts[name] += value
    check = (orig_distinct,orig_cell_trials,len(np.unique(starts)),len(old_cells))
    originally = tuple(prior[x] for x in ("distinct_native_test_bins_across_selected_frames",
                     "range_doppler_opportunities_with_repeats","number_distinct_time_windows","number_ground_cells"))
    if check!=originally:
        raise ValueError(f"Old real-array geometry opportunity counts differ: {check} vs {originally}")
    return dict(legacy_EGM96_full_distinct_native_RD=orig_distinct,
                legacy_EGM96_full_cell_native_RD=orig_cell_trials,multiheight_ASF_shared_group_cells=new_count,
                original_fixed_window_count=check[2],matched_water_use=counts)


def record_families(families):
    report={}
    for name in families[30]:
        a,b=(families[g][name] for g in (30,33))
        report[name] = dict(group_counts={"30":len(a),"33":len(b)},union_cells=len(a|b),
                            union_km2=len(a|b)*CELL_KM2,two_group_cells=len(a&b),
                            two_group_km2=len(a&b)*CELL_KM2)
    return report


def run():
    old = runpy.run_path(str(OLD/"measure.py"))
    detector = runpy.run_path(str(BLIND/"detect.py"))
    hydro = runpy.run_path(str(HYDRO/"study.py"))
    src = old["src"]
    m = old["M"]
    study = m["STUDY"]
    expected = read(BLIND/"blind.json")
    prior_lock = read(BLIND/"prelock.json")
    hydro_audit = read(HYDRO/"audit.json")
    water_audit = read(AREA/"audit.json")
    area_digest = sha((AREA/"audit.json").read_bytes())
    if prior_lock["base_area_audit_sha256"]!=area_digest or (
            expected["prelock_sha256"]!=sha((BLIND/"prelock.json").read_bytes())):
        raise ValueError("Former entire water array is not backed by its published calibration and prelock")
    rr = src.SOURCE.read
    chart_id = next(x for x in expected["geometry_receipts"] if x["data_class"]=="bathymetry")

    def source_read(url,*args,**kwargs):
        try:
            body, receipt = old["transient_retry"](rr,url,*args,**kwargs)
        except ValueError as error:
            if url!=chart_id["url"] or not any(str(error).endswith(f"({code})") for code in (502,503,504)):
                raise
            original = kwargs["params"]
            body, receipt = old["transient_retry"](rr,url,*args,**(kwargs|{"params":original|{"transport_check":"dec06"}}))
        if url==chart_id["url"] and receipt["sha256"]!=chart_id["sha256"]:
            raise ValueError("EMODnet transport did not return the exact original chart bytes")
        return body, receipt

    with TemporaryDirectory(prefix="norway_water_href_") as d, ThreadPoolExecutor(max_workers=3) as pool:
        water = pool.submit(hydro["read_tide"])
        geoid = pool.submit(hydro["height_model"],Path(d)/"href.tif")
        gauges, g_receipt = water.result()
        datum, h_receipt = geoid.result()
        if g_receipt["sha256"]!=hydro_audit["official_tide_gauges"]["sha256"] or (
                h_receipt["sha256"]!=hydro_audit["official_HREF2018B_grid"]["sha256"]):
            raise ValueError("Already established official hydrography source bytes changed")
        with patch.object(src.SOURCE,"read",source_read):
            data = old["geometry_retry"]()
            geo, proofs = m["cells_and_times"](data,water_audit)
        prod = data["production"]
        fixed = {g:detector["lock_windows"](geo[g],prod) for g in src.GROUPS}
        joins = {g:np.column_stack((info[0],info[2])).astype("<i8").tobytes() for g,info in fixed.items()}
        plan = write("prelock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
            executable_sha256=sha(Path(__file__).read_bytes()),previous_actual_wave_report_sha256=sha((BLIND/"blind.json").read_bytes()),
            previous_fixed_area_report_sha256=area_digest,public_hydrographic_sources=[g_receipt["sha256"],h_receipt["sha256"]],
            window_support_only_sha256={g:sha(x) for g,x in joins.items()},fixed_cells_union=prior_lock["area_cells_union"],
            waveform_or_AIS_data_read=0))
        print("Original 14,478 cell scope and each previous receive window are locked.",flush=True)
        families={}
        opp={}
        geometry={}
        for g,(ids,xyz,starts,tx,origin) in fixed.items():
            if len(ids)!=prior_lock["cells_per_group"][str(g)]:
                raise ValueError("Original known ground masks disagree")
            lon,lat,egm,surface,tide = corner_height(study,hydro,datum,gauges,geo[g],ids,starts,src.SOURCE.EPOCH.timestamp())
            a = physical_support(study,geo[g],prod,starts,lon,lat,egm)
            b = physical_support(study,geo[g],prod,starts,lon,lat,surface)
            if not np.all(a["focus"]):
                raise ValueError("Frozen EGM96 mask failed retrospective exact beam/range check")
            made={}
            for name in a:
                for branch,selected in (("EGM96",a[name]),("HREF_tide",b[name]),("both",a[name]&b[name])):
                    made[f"{name}_{branch}"] = set(map(tuple,ids[selected]))
            families[g] = made
            p, *_ = data["packets"][g]
            ww = expected["public_group_physics_and_source"][str(g)]
            new_xyz=src.GEO.xyz(lon,lat,surface)
            opp[g]=opportunity(starts,ids,b["focus"],xyz,new_xyz,tx,detector,prod,origin[0 if g==30 else 1],p,ww["scan"])
            geometry[g]=dict(delta_corner_height_m_quantile_0_50_100=np.quantile(surface-egm,[0,.5,1]).tolist(),
                station_interpolated_water_above_NN2000_m_quantile_0_50_100=np.quantile(tide,[0,.5,1]).tolist(),
                array_reread_in_prior_public_blind=dict(number_tiles=ww["source"]["number_tiles"],
                                                       ordered_group_sha256=ww["source"]["ordered_group_sha256"]))
            print(f"Group {g} old active array geometry and new matched opportunities verified.",flush=True)
    summary=record_families(families)
    if summary["focus_EGM96"]["union_cells"]!=prior_lock["area_cells_union"]:
        raise ValueError("Two known areas do not reproduce exact original unique area")
    keys=opp[30]["matched_water_use"]
    opportunities={k:sum(v["matched_water_use"][k] for v in opp.values()) for k in keys}
    result=dict(prelock_sha256=plan,conditional_area_same_original_window=summary,opportunities_on_common_ASF_water=opportunities,
        opportunities_by_group=opp,geo_physical_summary=geometry,marine_datum=h_receipt,regional_tide=g_receipt,
        EMODnet_actual_chart_receipt=next(r for r in proofs if r["url"]==chart_id["url"]),
        overall_geometry_received_public_bytes=sum(r["bytes"] for r in proofs)+h_receipt["bytes"]+g_receipt["bytes"],
        exact_historic_RD_counts_reproduced=True,matched_configurations_exclude_all_new_geography=True,
        freshly_read_echo_objects=0,new_alerts_scored=False,official_AIS_data_opened=False,
        absolute_electrical_direction_verified=False,formal_confirmation_scored=False)
    write("audit.json",result)
    print(json.dumps(dict(area=summary,rd=opportunities),sort_keys=True),flush=True)


if __name__=="__main__":
    run()

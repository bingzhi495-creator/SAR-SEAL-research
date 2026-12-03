"""Replay the admitted December 6 public FX aperture on two locked shoreline domains."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT / "sf_dec05_rd_detection"))
import replay as base
sys.path.insert(0,str(ROOT / "sf_federal_water_mask"))
from sf_nhd_water import federal_polygons, CLASSES

CASE = "sf_dec06"
EXPECTED = {"california_cusp": 2, "usgs_nhd": 1}


def read(path):
    return json.loads(path.read_bytes())


def waveform(source, older):
    reader=base.BoundedMetadata(source["official_cphd"])
    reader.session.trust_env=False
    try:
        meta=base.metadata(reader)
        _,xml,blocks,sign,encoding=meta
        n=int(xml.findtext("Data/Channel/NumVectors"))
        first=n//2-128
        channel,raw=base.pvp_array(reader,meta,first,256)
        width=int(channel.findtext("NumSamples"))
        index,q,offsets,checks=base.admissible_window(raw,first,width,*blocks["SIGNAL"],
                                                       int(channel.findtext("SignalArrayByteOffset")))
        extent=[int(offsets[0]),int(offsets[-1])+base.FX_BINS*8-1]
        epoch=datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z","+00:00"))
        clocks=[epoch+timedelta(seconds=float(q["TxTime"][i])) for i in (0,-1)]
        stamp=[t.isoformat() for t in clocks]
        if (encoding!="CF8" or n!=older["vectors"] or width!=source["raw_samples_per_pulse"]
                or reader.size!=older["cphd_total_bytes"] or index!=source["first_vector"]
                or extent!=source["first_last_read_bytes"] or stamp!=source["tx_utc"][::2]
                or checks["valid_flags"]!=64 or checks["n"]!=2048 or checks["samples_range"]!=source["samples_range"]):
            raise ValueError("Actual waveform support differs from the previously read exact source")
        z=base.read_signal(reader.url,reader.etag,reader.size,offsets)
        if z.shape!=(64,2048) or not np.isfinite(z).all() or not z.real.any() or not z.imag.any():
            raise ValueError("Bounded input is not a complete complex aperture")
        x=z*q.get("AmpSF",np.ones(64))[:,None]
        actual=base.calculate(sign,x,q)
        diagnostic=actual["aq"]
        if (list(actual["power"].shape)!=source["rd_shape"] or
                not np.allclose(actual["relative_range_m"][[0,-1]],source["slant_m"],rtol=0.,atol=1e-10)
                or diagnostic["checked_fast_direct_rel_error"] > 1e-10):
            raise ValueError("Direct replay disagrees with observed native support")
        return x,q,sign,clocks,dict(
            source_url=reader.url, current_etag=reader.etag, interval_number=len(offsets),
            byte_size_per_interval=base.FX_BINS*8, waveform_bytes=base.PULSES*base.FX_BINS*8,
            metadata_bytes=reader.total_read, source_total_bytes=reader.size,
            first_last_exact_bytes=extent, aperture_indices=[int(index),int(index+63)],
            subaperture_indices=[[int(index),int(index+31)],[int(index+32),int(index+63)]],
            waveform_sha256=sha256(z.astype("<c16").tobytes()).hexdigest(),tx_utc=stamp,
            original_spectrum_reproduced=True,range_endpoints_m=actual["relative_range_m"][[0,-1]].tolist(),
            direct_fast_transform_max_relative_error=diagnostic["checked_fast_direct_rel_error"])
    finally:
        reader.close()


def usgs_water(foot,waters):
    # Same local metre approximation for the 20-m cut as the original USGS receipt.
    lat,lon=foot.centroid.y,foot.centroid.x
    e=111319.491*np.cos(np.deg2rad(lat))
    n=111132.954
    to_m=lambda x,y: ((x-lon)*e,(y-lat)*n)
    to_deg=lambda x,y: (x/e+lon,y/n+lat)
    marine=transform(to_m,unary_union(waters))
    if not marine.is_valid or marine.is_empty:
        raise ValueError("Official federal water union is unavailable")
    return base.projected(transform(to_deg,marine.buffer(-20)))


def references(tracks,foot,inset,clock,xy,mask):
    source=base.eligible(tracks,foot,base.WaterMask(inset),clock)
    groups=[]
    moving=0
    for roles in source:
        points=np.asarray([coordinate for coordinate,_ in roles])
        points=np.column_stack(base.TO_UTM.transform(*points.T))
        speed=np.asarray([moving for _,moving in roles],dtype=bool)
        valid=base.within_grid(points,mask,xy)
        if valid.any():
            groups.append(points[valid])
            moving+=int((speed&valid).any())
    return len(source),groups,moving


def independent_match(distance,radius):
    m,n=distance.shape
    if not m or not n:
        return 0
    allowed=distance<=radius
    # A dummy column per reference makes missing associations possible.
    cost=np.full((m,n+m),m+1,dtype=int)
    cost[:,:n]=np.where(allowed,0,2*(m+1))
    rows,cols=linear_sum_assignment(cost)
    return int(np.count_nonzero(cost[rows,cols]==0))


def checked_scores(groups,alarms):
    result=base.summarize_matches(groups,alarms)
    distance=base.distances_to_alerts(groups,alarms)
    for radius in base.RADII:
        r=result[str(radius)]
        if independent_match(distance,radius)!=r["all_locked_peaks_maximum_matches"]:
            raise ValueError("Independent assignment disagrees")
        for row in r["fixed_workpoints"].values():
            if independent_match(distance[:,:row["alerts"]],radius)!=row["matches"]:
                raise ValueError("Independent capped assignment disagrees")
        maximum=r["all_locked_peaks_maximum_matches"]
        goal=min(len(groups),maximum)
        if not goal:
            r["first_prefix_with_all_covered_references"]=None
            continue
        # Verify first full prefix against independent assignments when attainable.
        if goal<len(groups):
            r["first_prefix_with_all_covered_references"]=None
            continue
        _,start=base.largest_match_and_first(distance,radius,goal)
        if (independent_match(distance[:,:start],radius)!=goal or
                independent_match(distance[:,:start-1],radius)>=goal):
            raise ValueError("Independent assignment disagrees on first full prefix")
        r["first_prefix_with_all_covered_references"]=start
    return result


def main():
    if any((HERE/n).exists() for n in ("lock.json","results.json","verification.json")):
        raise FileExistsError("A distinct verified directory is required for a repeat")
    old=read(ROOT/"independent_open_pair_novel"/"sf_pair.json")["scenes"][CASE]
    prior=read(ROOT/"sf_authoritative_water_pair"/"result.json")
    fprior=read(ROOT/"sf_federal_water_mask"/"result.json")
    source=next(x for x in read(ROOT/"independent_sf_fx64_probe"/"sf_fx64_probe.json")["outcomes"] if x["scene"]==CASE)
    jobspec,stem=base.SCENES[CASE]
    bounds=box(*fprior["NHD_query_bbox_wsen"])
    with ThreadPoolExecutor(5) as workers:
        wave=workers.submit(waveform,source,old["radar"])
        radar=workers.submit(base.radar_identity,base.ARCHIVE+f"{jobspec}/{stem}/{stem}")
        state=workers.submit(base.mapped_water,("california_cusp",base.WATER["california_cusp"]))
        federal=[workers.submit(federal_polygons,bounds,*layer) for layer in CLASSES]
        x,q,sign,clock,inputs=wave.result()
        foot,whole,radar_evidence=radar.result()
        _,ca,_,ca_inset=state.result()
        waters,fed=zip(*(j.result() for j in federal),strict=True)
    if ca_inset is None or radar_evidence["cphd"]!=inputs["source_url"]:
        raise ValueError("Cannot bind both coastlines to the fixed official waveform acquisition")
    if ca["geometry_response_sha256"]!=prior["water_sources"]["california_cusp"]["geometry_response_sha256"]:
        raise ValueError("Official CA geometry differs from the prior mapped water receipt")
    for actual,expected in zip(fed,fprior["NHD_layers"],strict=True):
        if actual["sha256"]!=expected["sha256"]:
            raise ValueError("Official USGS geometry differs from the prior mapped water receipt")
    domains={"california_cusp":ca_inset,"usgs_nhd":usgs_water(foot,waters)}
    output={}
    cells={}
    for label,inset in domains.items():
        xy,wet,xyz,nominal_area=base.image_scope(foot,inset)
        banks,masks,summaries,detail=base.scan(x,q,sign,xy,wet,xyz,beam=None)
        output[label]=(xy,banks,masks)
        cells[label]=dict(nominal_mapped_water_area_km2=nominal_area,areas_and_alert_counts=summaries,
                          phases_and_support=detail,candidate_and_mask_sha256=base.anonymous_bank_digest(banks,masks,xy))
    lock=dict(frozen_before_independent_ais=True, source=inputs, shoreline={"california_cusp":ca,"usgs_nhd":fed},
              chart_inward_buffer_m=20, common_grid_step_m=base.GRID, workpoint_z4=base.THRESHOLD,
              shortlist_counts=[5,20], one_to_one_radii_m=list(base.RADII), domains=cells,
              protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
              code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              formula_source_sha256=sha256(Path(base.__file__).read_bytes()).hexdigest(),
              formal_confirmation_scored=False)
    lock_path=HERE/"lock.json"
    base.write(lock_path,lock)
    lock_digest=sha256(lock_path.read_bytes()).hexdigest()
    print("Both coastline scopes and candidate banks frozen before AIS.",
          {label:scope["areas_and_alert_counts"]["geometry"]["grid_cells"] for label,scope in cells.items()},flush=True)

    _,_,reference_foot,pass_clock,transport,tracks=base.read_pass(CASE)
    if not reference_foot.equals_exact(foot,tolerance=1e-10) or pass_clock!=whole:
        raise ValueError("Independent score lost exact radar source identity")
    old_ais=prior["passes"][CASE]["ais"]
    if transport["response_sha256"]!=old_ais["response_sha256"] or transport["valid_time_rows"]!=109:
        raise ValueError("Independent archived reference replay differs")
    reference_results={}
    for label,inset in domains.items():
        xy,banks,masks=output[label]
        z={}
        for basis,interval in (("complete_pass_clock",whole),("native_short_window_clock",clock)):
            mapped,groups,moving=references(tracks,foot,inset,interval,xy,masks["geometry"])
            if basis=="complete_pass_clock" and mapped!=EXPECTED[label]:
                raise ValueError("The documented coastline reference count did not replay")
            z[basis]=dict(mapped_references=mapped,covered_references=len(groups),covered_speed_ge_1kn=moving,
                          measures={method:checked_scores(groups,alarms) for method,alarms in banks["geometry"].items()})
        reference_results[label]=z
        if base.anonymous_bank_digest(banks,masks,xy)!=cells[label]["candidate_and_mask_sha256"]:
            raise ValueError("Frozen radar scores or support changed")
    if sha256(lock_path.read_bytes()).hexdigest()!=lock_digest:
        raise ValueError("Radar lock changed during reference scoring")
    result=dict(lock_sha256=lock_digest, independent_reference_transport=transport,
                scores=reference_results, raw_or_individual_coordinates_saved=False,
                total_false_alarm_rate_estimable=False,formal_confirmation_scored=False)
    dest=HERE/"results.json"
    base.write(dest,result)
    base.write(HERE/"verification.json",dict(lock_sha256=lock_digest,results_sha256=sha256(dest.read_bytes()).hexdigest(),
                                            independent_hungarian_count_matches_all_caps=True,
                                            independent_hungarian_count_matches_all_complete_lists=True,
                                            frozen_candidate_masks_and_orders_reverified=True,
                                            exact_prior_waveform_replay_length_bytes=1_048_576))
    print("Completed both historical reference scopes.",flush=True)


if __name__=="__main__":
    main()

"""Measure predeclared hull-axis, antenna, and displaced points in the same public VV aperture."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PAIR = BASE / "oulu_eb0c_ais_native_support"
RAW = BASE / "oulu_eb0c_berth_native_windows"
HULL = BASE / "oulu_eb0c_or102_hull_geometry"
SHORE = BASE / "oulu_eb0c_berth_georeference"
STATIONS = (-70, -35, 0, 35, 70)
OFFSHORE = (0, 40, 80)
FILES=("geometry.json","readout.json")


def lateral_axis(heading, forward, starboard):
    t=np.deg2rad(heading)
    return np.array([forward*np.sin(t)+starboard*np.cos(t),
                     forward*np.cos(t)-starboard*np.sin(t)])


def public_offset(geod, point, offset):
    e,n=offset
    angle=float(np.rad2deg(np.arctan2(e,n)))
    return np.asarray(geod.fwd(*point,angle,float(np.linalg.norm(offset)))[:2])


def get_record(path):
    return json.loads(path.read_bytes())


def select_points(reference, geod, hull, coast):
    reported = hull["reported_dimensions_bow_stern_port_starboard_m"]
    assert reported == [14,174,12,15] and hull["nearby_true_heading_values_deg"] == [321]
    heading = hull["nearby_true_heading_values_deg"][0]
    center = (reported[0]-reported[1])/2
    starboard = (reported[3]-reported[2])/2
    offshore = lateral_axis(coast["water_normal_deg"], 1.,0.)
    north,east = coast["representative_lat_lon"]
    origin=(east,north)
    out={}
    checks={}
    for clock,ant in reference.items():
        out[f"antenna_{clock}"]=np.asarray(ant)
        for delta in OFFSHORE:
            for position in STATIONS:
                name=f"{clock}_{delta}_{position}"
                offset=lateral_axis(heading,center+position,starboard)+offshore*delta
                observed=public_offset(geod,ant,offset)
                az,_,distance=geod.inv(*origin,*observed)
                out[name]=observed
                checks[name]=float(lateral_axis(az,distance,0.)@offshore)
    for k,v in checks.items():
        if "_0_" not in k:
            assert v>0
    return out, checks


def compare(blocks, labels, geometry, shore):
    table = {}
    for delta in OFFSHORE:
        all_info=[]
        for position in STATIONS:
            selected = [f"{clock}_{delta}_{position}" for clock in ("receiver","device")]
            assert all(k in labels for k in selected)
            nominal = [branch[k][1] for branch in blocks.values() for k in selected]
            at_other_speeds = [branch[k][j] for branch in blocks.values() for k in selected for j in (0,2)]
            geos=[g[k] for g in geometry.values() for k in selected]
            full=all(g["centre_and_screening_range_supported"] and
                     g["minimum_nominal_relative_gain_over_pointing_variants_db"]>=-6. for g in geos)
            db = [x["local_same_frequency_background_db"] for x in nominal]
            summary = dict(axis_offset_from_centre_m=position, synthetic_offshore_displacement_m=delta,
                geometry_eligibility=full, min_max_db=[float(min(db)),float(max(db))],
                median_db=float(np.median(db)), shoreline_normal_min_max_m=[float(min(shore[k] for k in selected)),
                float(max(shore[k] for k in selected))],
                equal_frequency_gate_passes=int(sum(x["reaches_8db_and_both_frequency_controls"] for x in nominal)),
                velocity_sensitivity_gate_passes=int(sum(x["reaches_8db_and_both_frequency_controls"] for x in at_other_speeds)))
            all_info.append(summary)
        table[str(delta)] = dict(stations=all_info, geometry_common_stations=sum(x["geometry_eligibility"] for x in all_info),
                      stations_pass_all_clocks=sum(x["equal_frequency_gate_passes"]==4 and x["geometry_eligibility"] for x in all_info),
                      median_of_station_medians_db=float(np.median([x["median_db"] for x in all_info])))
    return table


def run(data, out):
    pair=runpy.run_path(str(PAIR/"study.py"))
    native=runpy.run_path(str(RAW/"study.py"))
    ais=runpy.run_path(str(pair["AISP"]/"probe.py"))
    coast=get_record(SHORE/"receipt.json")["berth_references"]["OR102"]
    hull=get_record(HULL/"receipt.json")
    published=get_record(PAIR/"readout.json")
    fixed=get_record(RAW/"geometry_refined.json")["windows"]["OR102"]
    expected=get_record(RAW/"readout_refined.json")["windows"]["OR102"]
    quay=get_record(RAW/"prelock_refined.json")
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(pair["anchor_positions"],data/"independent_public_coastal_pairs",fixed["planned_window_utc"],ais)
        b=pool.submit(native["setup"],data)
        ref,time_proof=a.result()
        _,radio,cal,production,grid,_=b.result()
    geo=native["W"]["GEOD"]
    more,shore=select_points(ref,geo,hull,coast)
    coords={**dict(zip(pair["CONTROL"],native["wet_points"](quay["quays"]["OR102"],quay["waterward_centre_m"]),strict=True)), **more}
    labels=tuple(coords)
    pts=np.asarray(list(coords.values()))
    assert all(radio["ear"].covers(Point(*p)) for p in pts)
    ecef=native["elevations"]({"site":pts},grid,out)["site"]
    matrix,report,fs,chirp=pair["geometry"](ecef,radio,cal,native,fixed,labels)
    bound=pair["stamp"](out/"geometry.json",dict(
        locked_before_echo=True, protocol_sha256=pair["sha"]((HERE/"PROTOCOL_ZH.md").read_bytes()),
        previous_native_verification_sha256=pair["sha"]((PAIR/"verification.json").read_bytes()),
        hull_receipt_sha256=pair["sha"]((HULL/"receipt.json").read_bytes()),
        shore_receipt_sha256=pair["sha"]((SHORE/"receipt.json").read_bytes()),
        anonymous_reference_time=time_proof, production=production, row_range=fixed["row_interval"],
        fixed_rectangular_support=report, formal_scored_area_km2=0))
    taper,objects,direct=pair["receive"](native,radio,expected,fixed,fs,chirp)
    output=pair["measure"](taper,matrix,radio,cal,labels,native)
    max_draw_db=0.
    for clock, bundle in output.items():
        for k in (*pair["CONTROL"],"antenna_receiver","antenna_device"):
            old_points=published["values"][clock][k]
            for now, old in zip(bundle[k], old_points, strict=True):
                for name in ("assumed_los_frequency_shift_m_s","reaches_8db_and_both_frequency_controls"):
                    assert now[name]==old[name],(clock,k,name)
                for name in ("local_same_frequency_background_db","target_minus_offset_frequency_db"):
                    max_draw_db=max(max_draw_db,float(np.max(abs(np.asarray(now[name])-old[name]))))
                    np.testing.assert_allclose(now[name],old[name],rtol=0.,atol=1.e-5,err_msg=f"{clock} {k} {name}")
    tab=compare(output,labels,report,shore)
    pair["stamp"](out/"readout.json",dict(geometry_sha256=bound, real_echo_bytes=sum(x["bytes"] for x in objects),
        same_echo_source_sha256=[x["sha256"] for x in objects], length_and_width=taper.shape,
        direct_error=direct, recovered_all_old_fixed_points=True, carried_point_max_drift_db=max_draw_db, nominal_case=tab, local_points=output,
        formal_scored_area_km2=0, confirmed_vessel_scattering=0, training_updates=0))


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if any((HERE/f).exists()!=args.verify for f in FILES):
        cli.error("Existing results must use --verify")
    with TemporaryDirectory(prefix="oulu_hull_axis_",dir=args.data) as work:
        tmp=Path(work)
        run(args.data,tmp)
        for f in FILES:
            if args.verify:
                a,b=[get_record(p/f) for p in (HERE,tmp)]
                if f=="geometry.json":
                    fa=a["anonymous_reference_time"].pop("port_source")
                    fb=b["anonymous_reference_time"].pop("port_source")
                    assert fa["url"]==fb["url"] and fa["status"]==fb["status"]==200
                    fa=a["production"].pop("cal_archive")
                    fb=b["production"].pop("cal_archive")
                    assert fa["sha256"]==fb["sha256"]
                else:
                    a.pop("geometry_sha256")
                    b.pop("geometry_sha256")
                assert a==b, f
            else:
                (tmp/f).replace(HERE/f)


if __name__=="__main__":
    main()

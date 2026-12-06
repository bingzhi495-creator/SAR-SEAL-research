"""Project a second public AIS archive over the registered 44A7 group-1 search domain."""

from argparse import ArgumentParser
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pyproj import Geod
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BLIND = BASE / "baltic_44a7_group1_blind_water"
PRIOR = BASE / "baltic_44a7_iw3_groups1_4_reference"
PROJECTION = BASE / "baltic_2024_aisstream_points" / "probe.py"
TIME = tuple(datetime.fromisoformat(f"2024-10-26T05:{x}+00:00").timestamp() for x in ("08:08","09:40"))
PROJECTION_CAP = 12_100_000
WGS = Geod(ellps="WGS84")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def public_projection():
    p = runpy.run_path(str(PROJECTION))
    columns = ("lat", "lon", "timestamp", "mmsi")
    p["select"].__globals__["COLUMNS"] = columns
    tail, etag, meta, footer = p["metadata"]()
    groups, ranges = p["select"](meta, *TIME)
    slices = [(i,min(b,i+p["PART_LIMIT"]-1)) for a,b in ranges for i in range(a,b+1,p["PART_LIMIT"])]
    n = len(tail)+sum(b-a+1 for a,b in slices)
    if n>PROJECTION_CAP:
        raise ValueError("Second archive projection exceeds the fixed 12.1 MB ceiling")

    def read_part(span):
        a,b = span
        raw, _ = p["get_exact"](a,b,etag)
        return a,raw

    with ThreadPoolExecutor(max_workers=6) as pool:
        arrays = list(pool.map(read_part,slices))
    spans = arrays+[(p["SIZE"]-len(tail),tail)]
    with p["pq"].ParquetFile(p["SparseFile"](spans,p["SIZE"])) as file:
        table = file.read_row_groups([g["index"] for g in groups], list(columns), use_threads=False)
    assert len(table)==sum(g["n"] for g in groups)
    a = {k:table[k].to_numpy() for k in columns}
    valid = ((a["timestamp"]>=TIME[0]) & (a["timestamp"]<=TIME[1]) & np.isfinite(a["lat"]) & np.isfinite(a["lon"])
             & (abs(a["lat"])<=90) & (abs(a["lon"])<=180))
    tracks = defaultdict(lambda:defaultdict(set))
    for i in np.flatnonzero(valid):
        if np.isfinite(a["mmsi"][i]) and int(a["mmsi"][i])>0:
            tracks[int(a["mmsi"][i])][int(a["timestamp"][i])].add((float(a["lon"][i]),float(a["lat"][i])))
    receipt = dict(source_url=p["URL"],http_status_verified_exact_ranges=206,
                   stable_object_etag=etag,primary_object_bytes=p["SIZE"],meta_footer_length=footer,
                   range_bodies_total_bytes=n,mixed_temporal_rows_with_coordinates=int(valid.sum()),
                   row_group_receipts=groups,rows_projected=len(table),exact_range_count=len(spans),
                   projected_columns=list(columns),all_temporal_keys=len(tracks),
                   message_field_distinguishes_AIS_class_and_role=False,
                   projection_body_keyless_sha256=sha256(b"".join(b for _,b in sorted(spans))).hexdigest())
    return tracks, receipt


def geometry(chart):
    study = runpy.run_path(str(BLIND/"study.py"))
    prior = runpy.run_path(str(PRIOR/"study.py"))
    pre_bytes = (BLIND/"prelock.json").read_bytes()
    pre = json.loads(pre_bytes)
    assert file_hash(BLIND/"study.py")==pre["source_sha256"]
    ranked = study["OLD"].read_bytes()
    assert sha256(ranked).hexdigest()==pre["ranking_source_sha256"]
    node, = (entry for entry in ast.parse(ranked).body if isinstance(entry,ast.Assign) and any(
        isinstance(v,ast.Name) and v.id=="LOS_SPEED" for v in entry.targets))
    speed = ast.literal_eval(node.value)
    geo,src,native,prod,poly,grid,origin,sizes,_,_ = study["admission"](prior,chart)
    support = study["native_support"](geo,native,prod,grid,origin,speed)
    (x,selected,component,rows,objects),_ = study["stripe"](native,support,sizes)
    digest = study["fingerprint"](sorted(selected.items()))
    assert digest==pre["frozen_domain_sha256"] and study["fingerprint"](sorted(component))==pre["largest_connected_component_sha256"]
    assert len(selected)==pre["chosen_water_cells"]==3310 and len(component)==257
    assert sorted([a,b,sizes[a,b]] for a,b in objects)==pre["exact_objects"]
    t = src.EPOCH.timestamp()+native["t"]
    assert TIME[0] <= min(t[s] for s in rows)-30 and max(t[s+63] for s in rows)+30 <= TIME[1]
    return study,prior,geo,src,native,prod,poly,grid,origin,selected,component,t,{
        "prior_prelock_sha256":sha256(pre_bytes).hexdigest(),"exact_domain_sha256":digest,
        "area_km2":len(selected)*.0625,"scored_grid_cells":len(selected),"spacing_m":study["STEP"],
        "largest_connected_cells":len(component),"domain_objects_metadata_only":len(objects),
        "columns":list(range(x,x+3)),"windows":len(rows),
        "actual_search_span_utc":[datetime.fromtimestamp(v,timezone.utc).isoformat() for v in (min(t[s] for s in rows),max(t[s+63] for s in rows))],
        "scientific_wave_or_candidate_bytes_read":0}


def get_position(bound, t):
    a,b,lo,hi = bound
    return lo+(hi-lo)*((t-a)/(b-a))


def join(tracks, d, archive):
    study, prior, geo,src,native,_,poly,grid,origin,selected,connected,t,_ = d
    group = study["G"]
    official, proof, old_motion = prior["refs"](geo,src,{group:(native,{k:grid[k] for k in selected},origin,poly)},archive)
    baseline = {int(key):(s,mid,bound,speed) for key,s,mid,bound,speed in official[group]}
    expected = json.loads((BLIND/"ais.json").read_bytes())["sparse_reference_source"]
    before, now = expected["official_AIS"], proof["official_AIS"]
    same_archive = ("source_url","sum_bytes_official_archive","crc32_of_public_csv","used_matching_local_zip")
    if any(before[k]!=now[k] for k in same_archive) or proof["stats"][group]!=expected["stats"][str(group)] or len(baseline)!=5:
        raise ValueError(f"Official domain membership or archive differs: {proof}")
    position = runpy.run_path(str(BASE/"denmark_measured_center_ais"/"geometry.py"))["track_position"]
    bracket = old_motion["brackets"]

    def cell(p):
        return tuple(np.floor(np.asarray(geo.equal_area(*p))/study["STEP"]).astype(int))

    mid = float(t.mean())
    nominal, middle_cell_match, strict = set(), set(), {}
    for key, messages in tracks.items():
        q,_ = position(messages,mid,30.)
        if q is not None and poly.covers(Point(*q)):
            nominal.add(key)
        options = []
        for start in native["starts"]:
            m = (t[start]+t[start+63])/2
            p,_ = position(messages,m,30.)
            if p is None:
                continue
            c = cell(p)
            if c not in selected or selected[c][0]!=start:
                continue
            middle_cell_match.add(key)
            bound = bracket(messages,m)
            ends = [position(messages,t[i],30.)[0] for i in (start,start+63)]
            if bound is not None and all(z is not None and cell(z)==c for z in ends):
                a,b,lo,hi = bound
                v = WGS.inv(*lo,*hi)[2]/(b-a)
                options.append((grid[c][0],start,m,bound,v,c))
        if options:
            strict[key] = min(options,key=lambda x:(x[0],x[1]))[1:]
    shared = set(strict)&set(baseline)
    same_window = [key for key in shared if strict[key][0]==baseline[key][0]]
    distances = [WGS.inv(*get_position(strict[k][2],strict[k][1]),
                         *get_position(baseline[k][2],baseline[k][1]))[2] for k in same_window]
    return dict(official_archive=proof["official_AIS"],official_prior_stats=proof["stats"][group],
                official_public_receipt_transport_differences={k:[before[k],now[k]] for k in before if before[k]!=now[k]},
                second_nominal_footprint_keys=len(nominal),second_registered_cell_midpoint_keys=len(middle_cell_match),
                second_full_aperture_keys=len(strict),second_largest_component_full_aperture_keys=sum(v[4] in connected for v in strict.values()),
                second_position_inferred_moving_1kn_keys=sum(v[3]>=prior["SPEED_KNOT"] for v in strict.values()),
                shared_strict_keys=len(shared),shared_strict_same_window_keys=len(same_window),
                official_keys_also_in_second_nominal_set=len(set(baseline)&nominal),
                official_strict_reference_keys_missing_from_second_strict=len(set(baseline)-set(strict)),
                new_unconfirmed_AIS_broadcast_keys_from_second=len(set(strict)-set(baseline)),
                shared_same_window_position_difference_m=None if not distances else [float(np.min(distances)),float(np.max(distances))],
                reference_positions_or_keys_persisted=0,same_broadcast_may_reach_both_feeds=True,
                civil_class_and_completeness_inferred_from_second_feed=False,formal_metrics_scored=False)


def main(chart, archive):
    with ThreadPoolExecutor(max_workers=2) as pool:
        fetch = pool.submit(public_projection)
        d = geometry(chart)
        print("Verified exact stored geometry",d[-1]["scored_grid_cells"],d[-1]["area_km2"],flush=True)
        tracks, p = fetch.result()
    print("Actual second AIS archive bytes",p["range_bodies_total_bytes"],"temporal rows",p["mixed_temporal_rows_with_coordinates"],flush=True)
    data = {"geometry":d[-1],"projection":p,"join":join(tracks,d,archive),
            "window_utc":[datetime.fromtimestamp(t,timezone.utc).isoformat() for t in TIME]}
    with (HERE/"receipt.json").open("x",encoding="utf-8") as out:
        out.write(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(json.dumps(data["join"],sort_keys=True),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("chart",type=Path)
    p.add_argument("archive",type=Path)
    args = p.parse_args()
    main(args.chart,args.archive)

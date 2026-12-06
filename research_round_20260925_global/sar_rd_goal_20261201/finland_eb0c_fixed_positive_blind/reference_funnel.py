"""Recover where previously nominal Finnish civil contacts lose geometric support."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point, shape

HERE = Path(__file__).resolve().parent


def run(data):
    study = runpy.run_path(str(HERE/"study.py"))
    fin = study["FIN"]
    sys.path.insert(0,str(fin))
    import finland
    import screen
    static = runpy.run_path(str(fin/"partial_static_rd.py"))
    april = runpy.run_path(str(study["APRIL"]))
    fixed, _, b27, _, _, gate, transfer, nor, dan = april["modules"]()
    src, geo = dan["src"], dan["geo"]
    src.EPOCH = study["EPOCH"]
    src.GPS_AT_EPOCH = (src.EPOCH-datetime(1980,1,6,tzinfo=src.EPOCH.tzinfo)).total_seconds()+18
    chart = data/"independent_pass_inventory"/"catalog_cache"/"ocean.json"
    cache = data/fin.name
    current = src.read
    with patch.object(src,"read",lambda *a,**k:april["retry"](current,*a,**k)):
        with ThreadPoolExecutor(max_workers=4) as pool:
            p = pool.submit(study["production"],data,src,geo,static)
            f = {g:pool.submit(study["headers"],src,g) for g in study["GROUPS"]}
            prod, _ = p.result()
            native = {g:v.result() for g,v in f.items()}
        measured, receipt = study["geometry"](data,src,geo,prod,native,chart,fixed,nor,gate,transfer,b27)
    plan = study["read"](HERE/"prelock.json")["actual_groups"]
    for g in study["GROUPS"]:
        for k in ("official_geom_subset_sha256","geometry_cells","supported_cells",
                  "support_cells_and_windows_sha256","planned_raw_objects","planned_echo_bytes","plan_sha256"):
            if plan[str(g)][k] != receipt[g][k]:
                raise ValueError(f"Fixed Finnish domain changed unexpectedly in {g}/{k}")
    official = {f["properties"]["index"]:f for f in study["read"](cache/"matched.geojson")["features"]}
    water = screen.masks(cache,data)["FIN"]
    clocks, types, _ = finland.load_day(cache)
    tr = {k:x for k,x in clocks["receiver"].items() if k in types}
    eligible = study["read"](fin/"partial_civilian_rd.json")["complete_windows_by_group"]

    def cell(p):
        return tuple(np.floor(np.asarray(geo.equal_area(*p))/study["GRID"]).astype(int))

    outcome = {}
    all_seen = set()
    for g in study["GROUPS"]:
        n, support, *_ = measured[g]
        params = official[g]["properties"]
        polygon = shape(official[g]["geometry"]).intersection(water)
        ocean, _ = geo.load_ocean(chart,polygon.bounds)
        centres = geo.grid(polygon,ocean,study["GRID"])
        sea = {tuple(k) for k in centres}
        illumination, _, _ = study["group_windows"](geo,prod,n,centres)
        t = n["t"] + src.EPOCH.timestamp()
        mid = (t[0]+t[-1])/2
        pos = finland.at(tr,mid,30)
        strict_nominal = {k:v for k,v in pos.items() if polygon.covers(Point(*v))}
        new = strict_nominal.keys() - all_seen
        all_seen.update(strict_nominal)
        exact = {z:finland.at(tr,float((t[z]+t[z+63])/2),30) for z in n["starts"]}
        windows = {
            k: [cell(points[k]) for points in exact.values() if k in points]
            for k in strict_nominal
        }
        nominal_boundary = {k for k,v in strict_nominal.items() if cell(v) not in sea}
        eligible_beam = {k for k,w in windows.items() if any(c in illumination for c in w)}
        guarded = {k for k,w in windows.items() if any(c in support for c in w)}
        outcome[g] = dict(nominal_civil_contacts=len(strict_nominal),first_in_these_group_order=len(new),
            prior_nominal_first_assigned_contacts=eligible[str(g)],
            outside_inner_wet_full_cell_at_group_middle=len(nominal_boundary),
            any_actual_window_midpoint_inside_inner_wet_cell=sum(any(c in sea for c in w) for w in windows.values()),
            any_actual_window_midpoint_inside_current_beam_cells=len(eligible_beam),
            any_actual_window_midpoint_inside_current_guarded_cells=len(guarded),
            any_actual_window_midpoint_in_its_own_guarded_cell=sum(
                any(k in x and cell(x[k]) in support and support[cell(x[k])][1]==s
                    for s,x in exact.items()) for k in strict_nominal))
    result = dict(group_outcomes=outcome,distinct_nominal_contacts=len(all_seen),
        prelock_sha256=study["file_hash"](HERE/"prelock.json"),
        official_ais_only_after_original_detector_seal=(HERE/"blind.json").is_file(),
        aggregated_only=True, new_waveform_bytes=0, formal_scoring_addition=0)
    study["write"]("reference_funnel.json",result)
    print(json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path)
    run(parser.parse_args().data_root)

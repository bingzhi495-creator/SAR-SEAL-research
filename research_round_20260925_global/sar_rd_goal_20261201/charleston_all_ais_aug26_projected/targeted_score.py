"""Read unscored geometry and direct/near identities from the Aug26 recheck."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

from aug26_score import acquisition,original
from read_aug26 import ETAG,STEM

HERE=Path(__file__).resolve().parent
GROUPS=(8,9)
ROLE_NAMES=("direct_interval","nearest_30s")
COLUMNS=("base_date_time","geometry","mmsi","vessel_type")
PAD=.018


def select(file,have,outline,clock):
    supplied={g:{p.col for p in have if p.group==g} for g in GROUPS}
    t0,center,t1=(t.tz_localize(None).to_datetime64() for t in clock)
    lower=(clock[1]-pd.Timedelta(seconds=180)).tz_localize(None).to_datetime64()
    upper=(clock[1]+pd.Timedelta(seconds=180)).tz_localize(None).to_datetime64()
    west,south,east,north=outline.bounds
    results={}
    matches=defaultdict(list)
    for group in GROUPS:
        cols=[k for k in COLUMNS if k in supplied[group]]
        if cols[:2]!=list(COLUMNS[:2]):
            continue
        complete=len(cols)==len(COLUMNS)
        count=dict(complete_identity_columns=complete, rows_decoded=0,time_window_rows=0,
                   missing_timestamps=0,invalid_time_window_points=0,expanded_scope_rows=0,
                   footprint_rows=0,direct_interval_rows=0,nearest_30s_rows=0,excluded_station_rows=0)
        for batch in file.iter_batches(batch_size=65536,row_groups=[group],columns=cols,use_threads=False):
            fields={c:batch.column(batch.schema.get_field_index(c)) for c in cols}
            stamps=fields["base_date_time"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
            count["rows_decoded"]+=len(batch)
            count["missing_timestamps"]+=int(np.isnat(stamps).sum())
            chosen=np.flatnonzero((lower<=stamps)&(stamps<=upper))
            count["time_window_rows"]+=len(chosen)
            if not len(chosen):
                continue
            points=shapely.from_wkb(fields["geometry"].take(chosen).to_pylist(),on_invalid="ignore")
            x,y=shapely.get_x(points),shapely.get_y(points)
            good=np.isfinite(x)&np.isfinite(y)
            nearby=good&(west-PAD<=x)&(x<=east+PAD)&(south-PAD<=y)&(y<=north+PAD)
            local=np.flatnonzero(nearby)
            count["invalid_time_window_points"]+=int((~good).sum())
            count["expanded_scope_rows"]+=len(local)
            hit=local[shapely.covers(outline,points[local])]
            when=stamps[chosen[hit]]
            count["footprint_rows"]+=len(hit)
            count["direct_interval_rows"]+=int(((t0<=when)&(when<=t1)).sum())
            count["nearest_30s_rows"]+=int((abs(when-center)<=np.timedelta64(30,"s")).sum())
            if complete and len(local):
                indexes=chosen[local]
                identities=fields["mmsi"].take(indexes).to_pylist()
                codes=fields["vessel_type"].take(indexes).to_pylist()
                for row,lon,lat,identity,code in zip(indexes,x[local],y[local],identities,codes,strict=True):
                    token="" if identity is None else str(identity)
                    if len(token)!=9 or not token.isdecimal() or token[0] not in "234567":
                        count["excluded_station_rows"]+=1
                        continue
                    stamp=pd.Timestamp(stamps[row]).tz_localize("UTC")
                    matches[token].append((stamp,float(lon),float(lat),int(code) if code is not None else 0,None))
        if count["rows_decoded"]!=file.metadata.row_group(group).num_rows:
            raise ValueError("Partially decoded NOAA row group")
        results[str(group)]=count
    return results,matches


def score(file,have):
    anchor=(HERE/"projected_result.json").read_bytes()
    prior=json.loads(anchor)
    source,outline,clock,retries=acquisition()
    if prior["etag"]!=ETAG or prior["acquisition"]!=STEM or prior["clock_utc"]!=source["pvp_utc"]:
        raise ValueError("Previous and targeted scene identity or timing differs")
    old=prior["verified_group_rows"]
    if set(old)!={"6","7"} or any(v["missing_timestamps"] or v["invalid_time_window_point"]
                                  or v["footprint_rows"] for v in old.values()):
        raise ValueError("Prior groups do not prove zero raw direct footprint rows for composition")
    groups,identity=select(file,have,outline,clock)
    location_complete=len(groups)==len(GROUPS) and all(
        not r["missing_timestamps"] and not r["invalid_time_window_points"] for r in groups.values())
    id_complete=location_complete and all(g["complete_identity_columns"] or not g["expanded_scope_rows"]
                                          for g in groups.values())
    result=dict(original_six_seven_receipt_sha256=sha256(anchor).hexdigest(),
                outline_access_retries=retries,verified_target_groups=groups,
                identity_complete_in_target_groups=id_complete,
                complete_four_group_geometry_direct_near=location_complete,
                cross_group_identity_conflict_audited=False,cross_group_bracketing_audited=False,
                modeled_common_water_scored=False)
    if location_complete:
        result["four_group_raw_footprint_rows"]={k:sum(g[k] for g in groups.values())
             for k in ("footprint_rows","direct_interval_rows","nearest_30s_rows")}
    if id_complete:
        counts=original.all_ais.evaluate(identity,outline,None,None,clock)
        result["target_group_only_id_counts"]={
            "by_role":{name:counts["by_role"][name]["in_footprint"] for name in ROLE_NAMES},
            "diagnostic_tight_with_target_group_brackets":counts["distinct_tight_footprint"],
            "type_groups_for_diagnostic_tight":counts["distinct_tight_footprint_vessel_type_groups"],
            "conflicts_between_target_groups_only":counts["class_or_duplicate_position_conflicts"]}
        print("Completed targeted anonymous inside-footprint counts",result["four_group_raw_footprint_rows"],flush=True)
    return result

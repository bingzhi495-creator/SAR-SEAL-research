"""Score the fixed civilian outline from time-aligned projected NOAA point columns."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests
import shapely
from urllib3.exceptions import HTTPError

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "charleston_all_ais_aug11"
ISOLATED = HERE.parents[1] / "charleston_projection_deps_20261203_tmp"
sys.path.insert(0, str(PRIOR))
if ISOLATED.is_dir():
    sys.path.insert(0, str(ISOLATED))
import all_ais

STEM = "CAPELLA_C09_SS_CPHD_HH_20240811231944_20240811231958"
GROUPS = (8, 9)
COLUMNS = ("base_date_time", "geometry", "mmsi", "vessel_type", "sog")
PAD_DEGREES = .018


def scene():
    prior = PUBLIC / "charleston_capella_august_admission" / "aug11_replay.json"
    original = next(e for e in json.loads(prior.read_bytes())["case_results"] if e["stem"]==STEM)
    failures = []
    for attempt in range(3):
        try:
            return original, all_ais.get_outline(original), failures
        except (requests.RequestException,HTTPError,TimeoutError) as exc:
            failures.append(type(exc).__name__)
            if attempt != 2:
                time.sleep(.5)
    raise TimeoutError(f"Exact public Capella outline fetch failed: {failures}")


def select(file, projected, outline, clock):
    have = defaultdict(set)
    for part in projected:
        have[part.group].add(part.col)
    group_counts = {}
    retained = defaultdict(list)
    left = (clock[1]-pd.Timedelta(seconds=180)).tz_localize(None).to_datetime64()
    right = (clock[1]+pd.Timedelta(seconds=180)).tz_localize(None).to_datetime64()
    west,south,east,north = outline.bounds
    for group in GROUPS:
        present = have[group]
        if not {"base_date_time","geometry"}.issubset(present):
            continue
        full = set(COLUMNS).issubset(present)
        cols = list(COLUMNS) if full else list(COLUMNS[:2])
        details = dict(full_payload_columns=full,rows_decoded=0,time_window_rows=0,
                       missing_timestamps=0, invalid_time_window_point=0,
                       expanded_scope_rows=0,footprint_rows=0,excluded_non_ship_station_rows=0)
        for batch in file.iter_batches(batch_size=65_536, row_groups=[group], columns=cols, use_threads=False):
            fields={name:batch.column(batch.schema.get_field_index(name)) for name in cols}
            timestamps=fields["base_date_time"].to_numpy(zero_copy_only=False).astype("datetime64[ns]")
            details["rows_decoded"]+=len(batch)
            details["missing_timestamps"]+=int(np.isnat(timestamps).sum())
            keep=np.flatnonzero((left<=timestamps)&(timestamps<=right))
            details["time_window_rows"]+=len(keep)
            if not len(keep):
                continue
            values=fields["geometry"].take(keep).to_pylist()
            geom=shapely.from_wkb(values,on_invalid="ignore")
            x,y=shapely.get_x(geom),shapely.get_y(geom)
            good=np.isfinite(x)&np.isfinite(y)
            details["invalid_time_window_point"]+=int((~good).sum())
            within=good&(west-PAD_DEGREES<=x)&(x<=east+PAD_DEGREES)&(south-PAD_DEGREES<=y)&(y<=north+PAD_DEGREES)
            local=np.flatnonzero(within)
            details["expanded_scope_rows"]+=len(local)
            details["footprint_rows"]+=int(shapely.covers(outline,geom[local]).sum())
            if not full or not len(local):
                continue
            rowids=keep[local]
            ids=fields["mmsi"].take(rowids).to_pylist()
            types=fields["vessel_type"].take(rowids).to_pylist()
            speed=fields["sog"].take(rowids).to_pylist()
            for row,lon,lat,identity,code,velocity in zip(rowids,x[local],y[local],ids,types,speed,strict=True):
                identifier="" if identity is None else str(identity)
                if len(identifier)!=9 or not identifier.isdecimal() or identifier[0] not in "234567":
                    details["excluded_non_ship_station_rows"]+=1
                    continue
                if velocity is not None and not (0<=velocity<=102.2):
                    velocity=None
                stamp=pd.Timestamp(timestamps[row]).tz_localize("UTC")
                retained[identifier].append((stamp,float(lon),float(lat),0 if code is None else int(code),velocity))
        if details["rows_decoded"]!=file.metadata.row_group(group).num_rows:
            raise ValueError("Decoded point row count mismatches verified metadata")
        group_counts[str(group)]=details
    return group_counts, retained


def score(file, verified):
    original, (_,outline,_,_,clock), failures=scene()
    scanned, retained=select(file,verified,outline,clock)
    complete_location=len(scanned)==len(GROUPS) and all(
        g["missing_timestamps"]==0 and g["invalid_time_window_point"]==0 for g in scanned.values())
    complete_scope=complete_location and all(g["full_payload_columns"] or g["expanded_scope_rows"]==0
                                             for g in scanned.values())
    summary=dict(official_aoi="current exact CPHD and GEC public outline using the previously verified pulse clock",
                 clock_utc=list(original["pvp_utc"]), former_modeled_water_area_km2=original["modeled_water_area_km2"],
                 outline_access_retries=failures, verified_group_rows=scanned,
                 complete_footprint_reference_scope=complete_scope,
                 modeled_water_scope_tested=False,
                 qualification_logged_as_formal=False)
    if complete_scope:
        counts=all_ais.evaluate(retained,outline,None,None,clock)
        summary["anonymous_qualification_counts"]=counts
        summary["modeled_water_reference_ceiling_from_footprint"]=counts["distinct_tight_footprint"]
        summary["eligible_at_footprint_ceiling"]=counts["distinct_tight_footprint"]>=4
        summary["requires_modeled_water_confirmation"]=counts["distinct_tight_footprint"]>=4
    return summary

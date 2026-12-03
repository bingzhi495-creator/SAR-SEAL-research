"""Keep exactly the already audited timestamp and identification rules for Aug26."""
import json
from pathlib import Path
import time

import requests
from urllib3.exceptions import HTTPError

from read_aug26 import CENTER, GROUPS, STEM
import score_projection as original

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent


def acquisition():
    witness=PUBLIC/"charleston_capella_august_admission"/"admission.json"
    source=next(v for v in json.loads(witness.read_bytes())["case_results"] if v["stem"]==STEM)
    if source["pvp_utc"][1]!=CENTER:
        raise ValueError("Previously locked Capella central clock differs")
    retries=[]
    for i in range(3):
        try:
            _,outline,_,_,clock=original.all_ais.get_outline(source)
            return source,outline,clock,retries
        except (requests.RequestException,HTTPError,TimeoutError) as exc:
            retries.append(type(exc).__name__)
            if i<2:
                time.sleep(.5)
    raise TimeoutError(f"Official Aug26 common footprint fetch failed: {retries}")


def score(file, complete_chunks):
    source,outline,clock,retries=acquisition()
    # The selection code is identical to the proven Aug11 implementation.
    original.GROUPS=GROUPS
    groups,memory=original.select(file,complete_chunks,outline,clock)
    location_complete=len(groups)==len(GROUPS) and all(
        not node["missing_timestamps"] and not node["invalid_time_window_point"] for node in groups.values())
    identity_complete=location_complete and all(
        node["full_payload_columns"] or not node["expanded_scope_rows"] for node in groups.values())
    result=dict(
        official_aoi="current exact CPHD and GEC public outline using the previously verified Aug26 pulse clock",
        clock_utc=list(source["pvp_utc"]),
        former_modeled_water_area_km2=source["modeled_water_area_km2"],
        outline_access_retries=retries,
        verified_group_rows=groups,
        complete_footprint_reference_scope=identity_complete,
        modeled_water_scope_tested=False,
        qualification_logged_as_formal=False,
    )
    if identity_complete:
        counts=original.all_ais.evaluate(memory,outline,None,None,clock)
        number=counts["distinct_tight_footprint"]
        result.update(anonymous_qualification_counts=counts,
                      modeled_water_reference_ceiling_from_footprint=number,
                      eligible_at_footprint_ceiling=number>=4,
                      requires_modeled_water_confirmation=number>=4)
        print(f"Aug26 18:20 anonymous tight footprint reference count: {number}",flush=True)
    return result

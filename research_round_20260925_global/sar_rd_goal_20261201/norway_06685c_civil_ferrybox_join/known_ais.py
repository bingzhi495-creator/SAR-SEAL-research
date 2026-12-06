"""Independently admit civil identity for existing fixed open Norway AIS references."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys
from time import sleep

import requests

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
OLD = PUB / "norway_06685c_blind_OS_CFAR"
MODEL = runpy.run_path(str(OLD / "detect.py"))
M = MODEL["M"]
HOST = "https://kystdatahuset.kystverket.no/ws"
DAY = "20240311"
CIVIL = frozenset(range(60,90)) | {30,31,32,33,34,36,37,50,52,53,54,58}
CIVIL_REGISTRY_NAME = {
    "fishing": "fishing", "fishing vessel": "fishing", "fishing vessels": "fishing",
    "fish catching": "fishing", "trawler": "fishing", "stern trawler": "fishing",
    "fish carrier": "civil_cargo", "general cargo ship": "civil_cargo", "general cargo": "civil_cargo",
    "cargo ship": "civil_cargo", "refrigerated cargo ship": "civil_cargo", "refrigerated cargo": "civil_cargo",
    "self discharging bulk carrier": "civil_cargo", "bulk carrier": "civil_cargo", "container ship": "civil_cargo",
    "passenger ship": "civil_passenger", "passenger": "civil_passenger", "ro-ro passenger ship": "civil_passenger",
    "passenger/ro-ro ship": "civil_passenger", "passenger ship/ro-ro cargo ship": "civil_passenger",
    "cruise ship": "civil_passenger", "ferry": "civil_passenger",
    "tug": "civil_service", "tugboat": "civil_service", "offshore supply ship": "civil_service",
    "research vessel": "civil_service", "research ship": "civil_service", "dredger": "civil_service",
    "fish farm support vessel": "civil_aquaculture_service",
}
ROUTES = {
    "static_day": ("/api/ais/statinfo/for-mmsis-time", {"start": f"{DAY}0000", "end": f"{DAY}2359"}, "mmsiIds"),
    "historic_static_registry": ("/api/ais_shipreg/statinfo/for-mmsis-time", {"start": 2024, "end": 2024}, "mmsiIds"),
    "registered_vessel_lookup": ("/api/ship/data/shipinfo/for-mmsis-imos", {}, "mmsi"),
    "combined_vessel_lookup": ("/api/ship/data/combined/for-mmsis-imos", {}, "mmsi"),
}


def admissible(tracks, scopes, eligible):
    result = {}
    for group, geom in scopes.items():
        valid = geom["cells"][250]["focus_6_shared"]
        midpoint = (geom["times"][0] + geom["times"][-1]) / 2
        keys = set()
        for key in eligible:
            observations = tracks[key]
            first = M["interpolated"](observations, midpoint, 30.)
            if first is None:
                continue
            cell = M["cell_at"](first[0], 250)
            if cell not in valid:
                continue
            times = M["fixed_cell_times"](cell,250,geom)
            fixed = [M["interpolated"](observations,t,30.) for t in times]
            if all(v is not None and M["cell_at"](v[0],250)==cell for v in fixed):
                keys.add(int(key))
        result[group] = keys
    return result


def read_route(proposal, keys):
    route, base, keyname = proposal
    query = base | {keyname: sorted(keys)}
    status = None
    for use_proxy in (False, True, False):
        try:
            with requests.Session() as client:
                client.trust_env = use_proxy
                client.auth = lambda req: req
                with client.post(HOST+route, json=query, headers={"Accept-Encoding": "identity"},
                                 stream=True, allow_redirects=False, timeout=(8,16)) as reply:
                    status = reply.status_code
                    if status in (401,403,404):
                        return {"route": route, "http": status, "state": "unavailable_anonymously"}, []
                    if status!=200:
                        continue
                    body = reply.raw.read(160_001)
                    assert 0 < len(body) <= 160_000
            break
        except (requests.RequestException, OSError):
            sleep(.25)
    else:
        return {"route": route, "http": status, "state": "connection_or_service_unavailable"}, []
    doc = json.loads(body)
    fields = sorted(doc) if isinstance(doc,dict) else None
    if isinstance(doc,dict):
        rows = doc.get("data",[])
    else:
        rows = doc
    if not isinstance(rows,list):
        raise ValueError("Unexpected response envelope for an open ship lookup")
    receipt = {"route": route, "http": status, "bytes": len(body), "envelope_fields": fields,
               "record_count": len(rows), "row_widths": sorted({len(row) for row in rows}),
               "object_field_names": sorted(set().union(*(set(row) for row in rows if isinstance(row,dict))))}
    return receipt, rows


def lookup_types(rows, expected):
    types, vessel_types, broad_groups = {}, {}, {}
    for row in rows:
        if not isinstance(row,dict):
            continue
        fields = {str(k).replace("_", "").lower(): value for k,value in row.items()}
        sid = fields.get("mmsi",fields.get("mmsiid"))
        if not sid or not str(sid).isdigit() or int(sid) not in expected:
            continue
        registered_type = fields.get("shiptypelevel5")
        if isinstance(registered_type,str) and registered_type.strip():
            name = registered_type.strip().lower()
            vessel_types.setdefault(int(sid), set()).add(name)
            broad_groups.setdefault(int(sid), set()).add(CIVIL_REGISTRY_NAME.get(name, "unclassified"))
        code = next((fields[k] for k in ("shiptype", "aisvesseltype", "aisshiptype", "vesseltype", "shiptypecode") if k in fields), None)
        if code is not None and str(code).isdigit() and 1 <= int(code) <= 99:
            types.setdefault(int(sid),set()).add(int(code))
    eligible = sum(bool(c) and c <= CIVIL for c in types.values())
    categorized = [next(iter(values)) for values in broad_groups.values()
                   if len(values)==1 and "unclassified" not in values]
    return {"verified_response_keys_with_ais_type": len(types), "civilian_consistent_keys": eligible,
            "unique_type_codes_counts": dict(Counter(str(next(iter(c))) for c in types.values() if len(c)==1)),
            "verified_response_keys_with_registry_type": len(vessel_types),
            "normalized_registry_category_aggregate": dict(Counter(categorized)),
            "civilian_consistent_registry_keys": len(categorized),
            "registry_type_aggregate_no_links_to_ship": dict(Counter(item for values in vessel_types.values() for item in values))}


def run(ordinary_domain):
    committed = json.loads((OLD/"prelock.json").read_bytes())
    old_area, domain, old_receipt = M["old_regions"](ordinary_domain)
    with ThreadPoolExecutor(2) as workers:
        track_job = workers.submit(M["acquire"], domain)
        model_job = workers.submit(MODEL["geometry"])
        tracks, receipt = track_job.result()
        original, grids, geometry_receipts, actual = model_job.result()
    _, original_keys = M["historic_keys"](tracks, old_area, original["packets"])
    keys = admissible(tracks, grids, original_keys)
    expected = set.union(*keys.values())
    assert actual == committed["base_area_audit_sha256"]
    assert {str(k):len(v) for k,v in keys.items()} == {"30":1,"33":4} and len(expected)==4
    with ThreadPoolExecutor(4) as workers:
        requested = {label:workers.submit(read_route,settings,expected) for label,settings in ROUTES.items()}
        checked = {}
        for label, job in requested.items():
            metadata, rows = job.result()
            checked[label] = metadata | lookup_types(rows, expected)
    return {"existing_references_matching_fixed_grid": {g:len(v) for g,v in keys.items()},
            "existing_references_unique": len(expected), "open_position_receipt": receipt,
            "official_identity_calls": checked, "geometry_read_bytes": sum(r["bytes"] for r in geometry_receipts),
            "historical_ordinary_fixed_region_receipt": old_receipt,
            "raw_positions_or_identities_saved": False, "native_waveform_bytes": 0, "formal_detector_metrics": None}


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Usage: known_ais.py ORDINARY_HISTORICAL_GEOMETRY_DIRECTORY")
    result = json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2, sort_keys=True) + "\n"
    (HERE / "static_result.json").write_text(result, encoding="utf8", newline="\n")
    print(result, flush=True)

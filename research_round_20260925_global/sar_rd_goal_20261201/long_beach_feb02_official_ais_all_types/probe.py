"""Recover the whole public NOAA day against the fixed Long Beach Feb 2 aperture."""

import argparse
from base64 import b64encode
from collections import Counter
from hashlib import md5, sha256
import json
from pathlib import Path
import sys
from time import monotonic, sleep

import pandas as pd
import requests
import shapely

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "unscored_short_cphd_reference"), str(PUBLIC / "long_beach_first_blind")]
from admit import extract_reference, official_support
import stream_ais

DAY = "2025-02-02"
SIZE = 208_756_063
ETE = "0x8DE89A8F239DAB3"
MD5 = "ze3DnuEoKoph3bVbso7T9w=="
CIVIL = set(range(60,90)) | {30,31,32,33,34,36,37,50,52,53,54,58}
BASE = ["mmsi","timestamp","lon","lat","vessel_type"]
PRIOR_SOURCE = PUBLIC / "long_beach_feb02_native_reference" / "receipt.json"
PRIOR_MASK = PUBLIC / "unscored_short_cphd_reference" / "admission_2025-02-02.json"


def read(path):
    return json.loads(path.read_bytes())


def cohorts(data):
    groups = {"all_typed_civilian":[], "cargo_tanker":[], "other_civilian":[]}
    excluded = Counter()
    for station, frame in data.groupby("mmsi"):
        if not (station.isdigit() and len(station)==9 and 201<=int(station[:3])<=775):
            excluded["nonstandard_station_keys"] += 1
            continue
        types = set(frame.vessel_type)
        if types - CIVIL or len({t//10 for t in types}) != 1:
            excluded["missing_excluded_or_inconsistent_type"] += 1
            continue
        cohort = "cargo_tanker" if min(types)>=70 else "other_civilian"
        groups["all_typed_civilian"].append(frame)
        groups[cohort].append(frame)
    sets = {k: pd.concat(v, ignore_index=True) if v else data.iloc[:0].copy() for k,v in groups.items()}
    return sets, dict(excluded)


def standard_public_chunk(start, etag):
    # The normal host HTTPS path returned stable bytes faster than the first transfer.
    stop = min(start+stream_ais.BLOCK, SIZE)-1
    h = {"Range": f"bytes={start}-{stop}", "If-Match": etag,
         "Accept-Encoding": "identity", "x-ms-range-get-content-md5": "true"}
    expected_size = stop-start+1
    for attempt in range(3):
        try:
            data = bytearray()
            deadline = monotonic()+42
            with requests.get(stream_ais.URL, headers=h, auth=lambda r:r, stream=True,
                              allow_redirects=False, timeout=(8,14)) as reply:
                assert reply.status_code==206 and reply.headers.get("ETag")==etag
                assert reply.headers["Content-Range"]==f"bytes {start}-{stop}/{SIZE}"
                for segment in reply.iter_content(64*1024):
                    if monotonic()>deadline:
                        raise requests.Timeout("Exact public HTTPS range deadline")
                    data.extend(segment)
                    assert len(data)<=expected_size
                if "Content-MD5" in reply.headers:
                    assert b64encode(md5(data).digest()).decode()==reply.headers["Content-MD5"]
            assert len(data)==expected_size
            return data
        except requests.RequestException:
            if attempt==2:
                raise
            sleep(attempt+1)


def geometry_counts(frame, clock, stac, support, wgs):
    # Station consistency has already been checked against original codes by cohort.
    # extract_reference uses the shared cargo/tanker implementation for association only.
    canonical = frame.assign(vessel_type=70)
    refs, info = extract_reference(canonical, None, stac, clock=clock)
    counts = {}
    for key, points in refs.items():
        x, y = wgs.transform([p.lon for p in points],[p.lat for p in points])
        n = int(shapely.covers(support,shapely.points(x,y)).sum())
        counts[key] = dict(official_nominal_footprint=len(points), common_modeled_water=n)
    return counts, {k: info[k] for k in ("expanded_scope_rows", "class_or_duplicate_position_conflicts", "distinct_ship_union")}


def main(out):
    prior = read(PRIOR_SOURCE)["radiometric_access_and_differential_RD"]
    mask = read(PRIOR_MASK)
    clock = prior["actual_PVP_UTC"]
    assert mask["pvp_clock"] == clock and mask["signal_offsets_sha256"] == prior["sha256_signal_offsets"]
    case, = (x for x in read(PUBLIC/"newark_march19_bounded_rd/intake.json")["items"] if x["date"]==DAY)
    nominal, = (x["utc_start_center_stop"] for x in
                read(PUBLIC/"us_port_cphd_reference_screen/intake.json")["cases_2025"]
                if x["utc_start_center_stop"][0].startswith(DAY))
    geometry, stac, common, wgs = official_support(case)
    assert geometry["pvp_clock"]==clock and geometry["etag"]==mask["etag"]
    assert geometry["count_common_modeled_core"]==mask["count_common_modeled_core"]==19881
    assert abs(geometry["area_common_modeled_core_km2"]-mask["area_common_modeled_core_km2"])<1e-8
    print("Verified previous aperture, geometry and modeled common water before AIS reads.",flush=True)

    stream_ais.URL=f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{DAY}.csv.zst"
    stream_ais.DAY, stream_ais.SIZE = DAY, SIZE
    stream_ais.chunk = standard_public_chunk
    rows, receipt = stream_ais.read(pd.Timestamp(clock[1]).timestamp(),stac.bounds)
    assert receipt["verified_whole_md5"]==MD5 and receipt["etag"].strip('"')==ETE
    frame = pd.DataFrame(rows,columns=BASE)
    frame["timestamp"] = pd.to_datetime(frame.timestamp,unit="s",utc=True)
    sets, excluded = cohorts(frame)
    aggregates = {}
    for key, items in sets.items():
        central, stats = geometry_counts(items,clock,stac,common,wgs)
        broader, _ = geometry_counts(items,[nominal[0],clock[1],nominal[-1]],stac,common,wgs)
        central["nominal_aperture_direct"] = broader["direct_interval"]
        aggregates[key] = dict(
            input_station_keys=int(items.mmsi.nunique()), input_rows=len(items),
            fixed_roles=central, extractor_aggregate=stats,
        )
    result = dict(
        official_noaa_day=receipt, source_day=DAY, matched_actual_clock=clock,
        nominal_aperture_clock=nominal, common_modeled_water_km2=geometry["area_common_modeled_core_km2"],
        common_water_model_cells=geometry["count_common_modeled_core"],
        ordinary_source_etag=geometry["etag"], acquisition_domain="civil Umbra X-band VV FX",
        prior_waveform_receipt_sha256=sha256(PRIOR_SOURCE.read_bytes()).hexdigest(),
        prior_mask_receipt_sha256=sha256(PRIOR_MASK.read_bytes()).hexdigest(),
        new_radar_signal_bytes=0, archived_source_bodies_saved=0, exact_ais_positions_saved=0,
        full_domain_ship_truth=False, detector_scored=False,
        allowed_reported_vessel_type_codes=sorted(CIVIL), excluded_station_counts=excluded,
        cohorts=aggregates,
    )
    with out.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")
    print(aggregates,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.output)


"""Read a preplanned Newark native aperture and align one complete public NOAA day."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import pandas as pd

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAY = "2025-09-21"
SIZE = 254_379_109
ETAG = "0x8DE89A8F15679CC"
MD5 = "hqLtowP0nvX9X4/4L60Ycw=="
LOCK = PUBLIC/"unscored_short_cphd_reference"/f"admission_{DAY}.json"
ALIGN = runpy.run_path(str(PUBLIC/"long_beach_feb02_official_ais_all_types"/"probe.py"))
RADAR = runpy.run_path(str(PUBLIC/"long_beach_feb02_native_reference"/"probe.py"))


def public_day(midpoint, bounds):
    stream = ALIGN["stream_ais"]
    chunk = ALIGN["standard_public_chunk"]
    chunk.__globals__["SIZE"] = SIZE
    stream.URL = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{DAY}.csv.zst"
    stream.DAY, stream.SIZE, stream.chunk = DAY, SIZE, chunk
    rows, access = stream.read(midpoint, bounds)
    assert access["etag"].strip('"') == ETAG and access["verified_whole_md5"] == MD5
    return rows, access


def main(output):
    predeclared = LOCK.read_bytes()
    config = json.loads(predeclared)
    read = ALIGN["read"]
    case, = [r for r in read(PUBLIC/"newark_march19_bounded_rd"/"intake.json")["items"] if r["date"] == DAY]
    nominal, = [r["utc_start_center_stop"] for r in
                read(PUBLIC/"us_port_cphd_reference_screen"/"intake.json")["cases_2025"]
                if r["utc_start_center_stop"][0].startswith(DAY)]
    mask, stac, common, wgs = ALIGN["official_support"](case)
    assert mask["pvp_clock"] == config["pvp_clock"] and mask["etag"] == config["etag"]
    assert mask["signal_offsets_sha256"] == config["signal_offsets_sha256"]
    assert mask["count_common_modeled_core"] == config["count_common_modeled_core"] == 15_087
    assert abs(mask["area_common_modeled_core_km2"]-config["area_common_modeled_core_km2"]) < 1e-8

    with ThreadPoolExecutor(max_workers=2) as executor:
        # Commit the existing ordinary geometry and read plan before using AIS.
        imaging = executor.submit(RADAR["recorded_aperture"], config)
        timestamp = pd.Timestamp(mask["pvp_clock"][1]).timestamp()
        traffic = executor.submit(public_day, timestamp, stac.bounds)
        r, ais = traffic.result()
        observed = imaging.result()
    assert observed["actual_PVP_UTC"] == config["pvp_clock"]

    frame = pd.DataFrame(r, columns=ALIGN["BASE"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, unit="s", utc=True)
    groups, excluded = ALIGN["cohorts"](frame)
    counts = {}
    for name, group in groups.items():
        main_result, audit = ALIGN["geometry_counts"](group,observed["actual_PVP_UTC"],stac,common,wgs)
        earlier_norm, _ = ALIGN["geometry_counts"](
            group,[nominal[0],observed["actual_PVP_UTC"][1],nominal[-1]],stac,common,wgs)
        main_result["nominal_aperture_direct"] = earlier_norm["direct_interval"]
        counts[name] = dict(input_rows=len(group), input_unique_broadcast_keys=int(group.mmsi.nunique()),
                            fixed_roles=main_result, extractor_aggregate=audit)
    result = dict(
        predeclared_reference_path=str(LOCK.relative_to(PUBLIC)).replace("\\","/"),
        predeclared_reference_sha256=sha256(predeclared).hexdigest(),
        full_controlled_NOAA_archive=ais, native=observed, cohorts=counts, input_station_exclusions=excluded,
        mode="Umbra X-band VV pre-imaging FX phase history; not Sentinel-1 IW Level-0",
        official_nominal_aperture=nominal, common_modeled_water_km2=mask["area_common_modeled_core_km2"],
        common_modeled_water_grid_cells=mask["count_common_modeled_core"],
        exact_waveform_retained_bytes=0, per_ship_positions_retained=0,
        venue_wide_identity_census=False, detector_evaluated=False,
    )
    with output.open("x", encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(observed["actual_PVP_UTC"],observed["range_Doppler_shape"],flush=True)
    print(counts,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)

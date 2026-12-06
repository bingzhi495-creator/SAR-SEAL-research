"""Use the public Savannah geometry replay and official all-type NOAA AIS."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREFLIGHT = PUBLIC/"independent_cphd_band_preflight"
sys.path.insert(0,str(PREFLIGHT))
import savannah_lock as original

ALIGN = runpy.run_path(str(PUBLIC/"long_beach_feb02_official_ais_all_types"/"probe.py"))
DAY = "2025-08-03"
SIZE = 288_933_064
ETAG = "0x8DE89A8F5C589E2"
MD5 = "FRZqg1iTTAhTjKXLqCSZGw=="


class EphemeralBank:
    """Supply storage to the unmodified public replay without writing its arrays."""

    def __init__(self):
        self.data = None

    def mkdir(self, exist_ok):
        assert exist_ok is False and self.data is None

    def __truediv__(self, name):
        assert name == "rank_bank.npz"
        return self

    @contextmanager
    def open(self, mode):
        assert mode == "xb" and self.data is None
        with BytesIO() as buf:
            yield buf
            self.data = buf.getvalue()

    def read_bytes(self):
        assert self.data is not None
        return self.data


def replay():
    previous_bytes = (PREFLIGHT/"savannah_lock.json").read_bytes()
    previous = json.loads(previous_bytes)
    captured = {}
    original.write = lambda path, result: captured.__setitem__(path.name,result)
    bank = EphemeralBank()
    original.run(bank)
    assert "savannah_terminal.json" not in captured
    current = captured["savannah_lock.json"]
    compare = ["pvp_clock","source_etag","signal_transfer","valid_water_cells",
               "candidates","reference_read_before_lock","protocol_sha256","source_manifest_sha256"]
    assert all(current[key] == previous[key] for key in compare)
    assert abs(current["valid_water_km2"]-previous["valid_water_km2"])<1e-8
    with np.load(BytesIO(bank.read_bytes()), allow_pickle=False) as output:
        common = shapely.from_wkb(output["domain_wkb"].tobytes())
    capture = dict(current_public_replay=current,
                   earlier_public_lock_sha256=sha256(previous_bytes).hexdigest(),
                   common_geometry_matches_old_counts_area_and_clock=True,
                   regenerated_bank_bytes_equal_published_digest=(
                       current["candidate_bank_sha256"]==previous["candidate_bank_sha256"]))
    return common, capture


def archive(t, bounds):
    stream = ALIGN["stream_ais"]
    chunk = ALIGN["standard_public_chunk"]
    chunk.__globals__["SIZE"] = SIZE
    stream.URL = f"https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-{DAY}.csv.zst"
    stream.DAY, stream.SIZE, stream.chunk = DAY, SIZE, chunk
    rows, receipt = stream.read(pd.Timestamp(t).timestamp(), bounds)
    assert receipt["verified_whole_md5"]==MD5 and receipt["etag"].strip('"')==ETAG
    return rows,receipt


def main(output):
    common, signal = replay()
    lock = signal["current_public_replay"]
    clocks = lock["pvp_clock"]
    print("Exact published clock, water and radar criteria reproduced. Begin anonymous NOAA day.",flush=True)
    load = ALIGN["read"]
    cfg, = [x for x in load(PREFLIGHT/"results.json")["results"] if x["date"]==DAY]
    nominal, = [r["utc_start_center_stop"] for r in
                load(PUBLIC/"us_port_cphd_reference_screen"/"intake.json")["cases_2025"]
                if r["utc_start_center_stop"][0].startswith(DAY)]
    stac,_ = original.footprint({"stac":cfg["provider_public_stac"]})
    wgs = Transformer.from_crs(4326,32617,always_xy=True)
    rows, ais = archive(clocks[1], stac.bounds)
    frame = pd.DataFrame(rows,columns=ALIGN["BASE"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp,unit="s",utc=True)
    groups, excluded = ALIGN["cohorts"](frame)
    results = {}
    for name, group in groups.items():
        central, readout = ALIGN["geometry_counts"](group,clocks,stac,common,wgs)
        full, _ = ALIGN["geometry_counts"](
            group,[nominal[0],clocks[1],nominal[-1]],stac,common,wgs)
        central["nominal_aperture_direct"] = full["direct_interval"]
        results[name] = dict(input_rows=len(group), role_counts=central,
                             stations=int(group.mmsi.nunique()), reference_aggregate=readout)
    old = load(PREFLIGHT/"savannah_score.json")["cohort_results"]
    roles = dict(direct_interval="actual_short_aperture_direct",nearest_30s="nearest_30s",
                 bracket_60s="bracket_60s",bracket_120s="bracket_120s",
                 nominal_aperture_direct="nominal_aperture_direct")
    checks = {
        k: results["cargo_tanker"]["role_counts"][k]==dict(
            official_nominal_footprint=old[v]["nominal"],common_modeled_water=old[v]["water_supported"])
        for k,v in roles.items()
    }
    result = dict(
        date=DAY, source_archive=ais, current_native_signal_replay=signal, cohorts=results,
        fixed_short_window_utc=clocks, catalogue_collection_utc=nominal,
        previous_cargo_tanker_counts_reproduced_by_role=checks,
        atlas_scope="Civil X-band VV pre-image phase history, held independent from any Sentinel-1 IW score",
        excluded_station_counts=excluded, known_unbroadcast_vessels_covered=False,
        current_detector_matches_scored=False, source_bodies_saved=0, station_positions_saved=0,
    )
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")
    print(results,checks,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

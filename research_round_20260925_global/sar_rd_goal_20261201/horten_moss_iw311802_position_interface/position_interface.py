"""Resolve frozen 311802 reference positions in memory and expose only aggregate smoke output."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

from shapely.geometry import Point

BASE = Path(__file__).resolve().parent.parent
ET_DIR = BASE / "horten_moss_entur_burst_backtest"
AIS_DIR = BASE / "horten_moss_kystverket_position_join"
ET_SHA = "3fd801963f4e03a1df6e96e30bfc8115b5213de97d97432ad189f64b15cd36ba"
AIS_SHA = "dd3155102ed1ab223a9b3edd7afabd32941899967550da995015072f2c965d4b"
START = datetime.fromisoformat("2026-12-06T16:53:46.466957+00:00")
END = datetime.fromisoformat("2026-12-06T16:53:49.552347+00:00")
TAKE = "00B231"
VALID_PARENTS = {
    "S1D_IW_RAW__0SDV_20261206T165344_20261206T165416_005787_00B231_0C85.SAFE",
    "S1D_IW_RAW__0SDV_20261206T165319_20261206T165351_005787_00B231_379E.SAFE",
}
CMR_IDS = {"G4442601200-ASF", "G4442601345-ASF"}


def _load_json(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected public receipt version: {path.name}")
    return json.loads(data)


def _readers():
    spec = spec_from_file_location("official_kystverket_audit", AIS_DIR / "probe.py")
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    return reader


def _resolve(epoch, before, after, interpolate):
    if epoch.tzinfo is None or epoch.utcoffset() is None:
        raise ValueError("A timezone-aware acquisition clock is required")
    if not START <= epoch <= END:
        raise ValueError("The query clock must fall within the frozen burst")
    gap = (after[0] - before[0]).total_seconds()
    fraction = (epoch - before[0]).total_seconds() / gap
    return interpolate(before[1], after[1], fraction)


def _interpolator(before, after, interpolate):
    def position_at(epoch):
        return _resolve(epoch, before, after, interpolate)

    return position_at


def apply_to_311802(consumer):
    """Call consumer once for each independent position resolver and return aggregate counts.

    Each resolver takes one aware datetime within the official 311802 burst and gives a
    WGS84 longitude/latitude pair. Use it only in memory. Consumer must not print, retain,
    or serialize the resolver, positions, or candidate-specific outputs. This function
    does not provide identities and ignores callback return values.
    """
    reference = _load_json(ET_DIR / "receipt.json", ET_SHA)
    frozen = _load_json(AIS_DIR / "receipt.json", AIS_SHA)["scans"][TAKE]
    reader = _readers()
    burst = next(b for b in reference["official_radar_and_aggregate_matches"][TAKE]["records"]
                 if {r["id"] for r in b["concepts"]} == CMR_IDS)
    if {p["name"] for p in burst["parents"]} != VALID_PARENTS:
        raise ValueError("Unexpected Level-0 parent lineage")
    if list(map(reader.dt, (burst["BeginningDateTime"], burst["EndingDateTime"]))) != [START, END]:
        raise ValueError("Unexpected burst clock")
    quays = {k:[(q["longitude"], q["latitude"]) for q in v["quays"]]
             for k,v in reference["quays"].items()}
    fet = frozen["ais"]["parameters"]
    if fet["bbox"] != reader.BOX or (fet["start"], fet["end"]) != reader.QUERIES[TAKE]:
        raise ValueError("Unexpected bounded public AIS query")
    _, (replay, tracks) = reader.kyst((TAKE, reader.QUERIES[TAKE]))
    geometry = [reader.polygons(c["id"])[1] for c in burst["concepts"]]
    actual = reader.inspect_burst(burst, geometry, tracks, quays)
    if actual != frozen["result"]:
        raise ValueError("Replayed evidence differs from the frozen aggregate")
    if replay["position_rows_received"] != frozen["ais"]["position_rows_received"]:
        raise ValueError("The official bounded AIS query returned a different number of rows")

    resolvers = []
    matched = set()
    for trip in burst["brackets"]["actual_two_endpoint_crossing"]:
        dep, arr = (quays[d] for d in trip["direction"])
        lower = START - timedelta(seconds=trip["lower_margin_s"])
        upper = END + timedelta(seconds=trip["upper_margin_s"])
        pairs = reader.pick_candidates(tracks, lower, upper, dep, arr, 90, 350)
        if len(pairs) != 1:
            raise ValueError("Expected a unique anonymous position trace")
        key, _ = pairs[0]
        if key in matched:
            raise ValueError("Two study records select one trace")
        matched.add(key)
        before = max((row for row in tracks[key] if row[0] < START), default=None)
        after = min((row for row in tracks[key] if row[0] > END), default=None)
        if before is None or after is None:
            raise ValueError("A route trace no longer brackets the exact burst")
        resolve = _interpolator(before, after, reader.interpolate)
        for clock in (START, START+(END-START)/2, END):
            point = Point(resolve(clock))
            if not all(any(p.covers(point) for p in group) for group in geometry):
                raise ValueError("The interpolant leaves the official dual-pol coverage")
        resolvers.append(resolve)
    if len(resolvers) != 3:
        raise ValueError("Unexpected number of eligible civil trip references")
    del tracks, matched
    for resolve in resolvers:
        _consume_once(consumer, resolve)
    return {"burst": "311802", "datatake": TAKE, "begin_utc": START.isoformat(),
            "end_utc": END.isoformat(), "cmr_ids": sorted(CMR_IDS),
            "raw_parents": sorted(VALID_PARENTS), "unique_references": len(resolvers),
            "dual_pol_geometry_checks": len(resolvers)*3*2,
            "official_ais_http": replay["http"], "official_ais_metadata_bytes": replay["bytes"],
            "bounded_ais_vertices": replay["position_rows_received"],
            "public_frozen_receipts_verified": 2, "new_scientific_radar_bytes": 0,
            "new_independently_scoreable_water_km2": 0}


def _consume_once(consumer, resolve):
    active_resolver = resolve

    def position_at(epoch):
        if active_resolver is None:
            raise ValueError("This position callback has ended")
        return active_resolver(epoch)

    try:
        consumer(position_at)
    finally:
        active_resolver = None


def smoke():
    eligible = 0
    rejected_clocks = 0
    ended_callbacks = []

    def check(position_at):
        nonlocal eligible, rejected_clocks
        for clock in (START, START+(END-START)/2, END):
            lon, lat = position_at(clock)
            if not 10.480 <= lon <= 10.667 or not 59.405 <= lat <= 59.440:
                raise ValueError("Resolved clock outside the approved public corridor")
            eligible += 1
        for clock in (START.replace(tzinfo=None), START-timedelta(microseconds=1),
                      END+timedelta(microseconds=1)):
            try:
                position_at(clock)
            except ValueError:
                rejected_clocks += 1
            else:
                raise ValueError("A failed timezone or window guard unexpectedly passed")
        # Retain only the expiring wrapper to test callback lifetime, never a position.
        ended_callbacks.append(position_at)

    summary = apply_to_311802(check)
    expired = 0
    for ended in ended_callbacks:
        try:
            ended(START)
        except ValueError:
            expired += 1
        else:
            raise ValueError("A completed callback retained a working resolver")
    if eligible != 9 or rejected_clocks != 9 or expired != 3:
        raise ValueError("Unexpected callable coverage")
    return summary | {"interpolated_callable_points_not_retained":eligible,
                      "expected_invalid_clock_rejections":rejected_clocks,
                      "post_callback_access_rejections":expired}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("smoke_receipt",type=Path)
    arguments = cli.parse_args()
    report = smoke()
    arguments.smoke_receipt.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")

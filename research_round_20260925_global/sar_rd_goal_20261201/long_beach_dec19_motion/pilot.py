"""Freeze a fresh Long Beach pilot, then score published cargo/tanker references."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "public_motion_rd_transfer"))
from measure import CHANNELS, MemoryPhaseFile, lock as freeze, metadata, read, save
from sample import pvp_array

SPEC = HERE / "source.json"


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def native_window(spec):
    file = MemoryPhaseFile(spec["CPHD"])
    try:
        parsed = metadata(file)
        xml = parsed[1]
        channel, first = pvp_array(file, parsed, 0, 1)
        n = int(channel.findtext("NumVectors"))
        _, last = pvp_array(file, parsed, n-1, 1)
        stamp = xml.findtext("Global/Timeline/CollectionStart")
        epoch = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        native = [epoch + timedelta(seconds=float(a["TxTime"][0])) for a in (first,last)]
        nominal = [datetime.fromisoformat(t) for t in spec["nominal_transmit_utc"]]
        offset = [(a-b).total_seconds() for a,b in zip(native,nominal,strict=True)]
        assert native[0] < native[1]
        return dict(transmit_utc=[t.isoformat() for t in native], nominal_endpoint_difference_seconds=offset,
                    endpoint_agreement_2s=max(map(abs,offset)) <= 2.,
                    raw_vectors=n, samples_per_vector=int(channel.findtext("NumSamples")),
                    token_bytes_read=file.total_read, object_etag=file.etag,
                    radar_array_read=False, reference_identity_read=False)
    finally:
        file.close()


def lock(spec, project, scratch, case_dir=HERE):
    clock = native_window(spec)
    save(case_dir / "native_clock.json", clock)
    if not clock["endpoint_agreement_2s"]:
        raise RuntimeError("Native CPHD endpoints disagree with the preregistered STAC time")
    water = scratch / "ordinary_water"
    water.mkdir(parents=True, exist_ok=True)
    freeze(spec,project,water,scratch,case_dir,allow_fallback=True)
    state = read(case_dir/"lock.json")
    assert state["reference_read"] is False and state["formal_confirmation_scored"] is False
    assert state["source_etag"] == clock["object_etag"]
    save(case_dir/"blind_verification.json", dict(lock_sha256=fingerprint(case_dir/"lock.json"),
          native_clock_sha256=fingerprint(case_dir/"native_clock.json"), public_source_sha256=fingerprint(case_dir / "source.json"),
          accepted_cphd_time_and_source=True, preliminary_reference_counts_known=True,
          precise_reference_locations_used_for_radar=False, formal_confirmation_scored=False))


def score(spec, scratch, destination=None, case_dir=HERE):
    if destination is None:
        destination = case_dir / "results.json"
    from score_motion import daily_rows, match, references, stamp

    check = read(case_dir/"blind_verification.json")
    assert check["lock_sha256"] == fingerprint(case_dir/"lock.json")
    assert check["native_clock_sha256"] == fingerprint(case_dir/"native_clock.json")
    assert check["public_source_sha256"] == fingerprint(case_dir / "source.json")
    lock = read(case_dir/"lock.json")
    assert spec["case"] == lock["case"] and not lock["reference_read"]
    product = scratch/"locked_alerts.npz"
    assert lock["locked_npz_sha256"] == fingerprint(product)
    with np.load(product, allow_pickle=False) as f:
        polygon = shapely.from_wkb(f["domain_wkb"].tobytes())
        candidates = {arm:f[arm] for arm in CHANNELS}
    to_ll = Transformer.from_crs(spec["epsg"],4326,always_xy=True)
    to_xy = Transformer.from_crs(4326,spec["epsg"],always_xy=True)
    bounds = to_ll.transform_bounds(*polygon.bounds,densify_pts=21)
    clocks = tuple(map(stamp,lock["windows"][1]["transmit_utc"]))
    whole = tuple(map(stamp,read(case_dir/"native_clock.json")["transmit_utc"]))
    assert whole[0] <= clocks[0] < clocks[1] < clocks[2] <= whole[1]
    rows, receipt = daily_rows(spec["day"], clocks[1], bounds)
    assert receipt["zip_crc32"] == spec.get("reference_member_crc32", "2d9a2cbc")
    assert receipt["parsed_member_rows"] == spec.get("reference_member_rows", 138700)
    groups = references(rows,clocks,whole)
    measured = {}
    for field, known in groups.items():
        points = np.asarray(known).reshape(-1,2)
        x, y = to_xy.transform(*points.T)
        near = points[shapely.intersects_xy(polygon,x,y)]
        arms = {}
        for arm, calls in candidates.items():
            arms[arm] = {label:match(near,a,to_ll) for label,a in (
                ("top5",calls[:5]),("top20",calls[:20]),("z4",calls[calls[:, 0] >= 4]))}
        measured[field] = dict(scored=len(near), matches=arms)
    save(destination,dict(case=spec["case"],lock_sha256=check["lock_sha256"],
        reference_view_after_lock=True, archive=receipt, groups=measured,
        true_precision_and_false_alarm_available=False, formal_confirmation_scored=False))
    print({k:v["scored"] for k,v in measured.items()},flush=True)


def verify(spec, scratch, case_dir=HERE):
    lock_record = read(case_dir/"lock.json")
    clock = read(case_dir/"native_clock.json")
    assert lock_record["native_shape"] and lock_record["source_etag"] == clock["object_etag"]
    assert all(item["pulses"] == spec.get("pulse_count", 64) and item["timing"]["checked_fast_direct_rel_error"] < 1e-9
               for item in lock_record["windows"])
    product = scratch/"locked_alerts.npz"
    assert lock_record["locked_npz_sha256"] == fingerprint(product)
    with np.load(product,allow_pickle=False) as f:
        area = shapely.from_wkb(f["domain_wkb"].tobytes())
        assert abs(area.area / 1e6 - lock_record["searched_area_km2"]) < 1e-9
        for arm in CHANNELS:
            values = f[arm]
            assert np.all(shapely.intersects_xy(area,values[:,1],values[:,2]))
            assert len(values) == lock_record["proposals"][arm]["candidates"]
            assert int((values[:,0] >= 4).sum()) == lock_record["proposals"][arm]["cutoff4"]
    with TemporaryDirectory(prefix="long_beach_ais_replay_") as tmp:
        path = Path(tmp)/"repeat.json"
        score(spec,scratch,path,case_dir)
        assert path.read_bytes() == (case_dir/"results.json").read_bytes()
    save(case_dir/"verification.json",dict(search_area_and_all_candidates_verified=True, native_fft_check=True,
         independent_range_reference_replay_identical=True, lock_sha256=fingerprint(case_dir/"lock.json"),
         results_sha256=fingerprint(case_dir/"results.json"), formal_confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("lock","score","verify"))
    p.add_argument("project",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--case-dir",type=Path,default=HERE)
    a=p.parse_args()
    spec = read(a.case_dir / "source.json")
    if a.phase == "lock":
        lock(spec,a.project,a.scratch,a.case_dir)
    elif a.phase == "score":
        score(spec,a.scratch,case_dir=a.case_dir)
    else:
        verify(spec,a.scratch,a.case_dir)

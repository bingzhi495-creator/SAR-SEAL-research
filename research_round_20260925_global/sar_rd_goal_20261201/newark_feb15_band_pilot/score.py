"""Score the independently sealed Newark subband on its exact public AIS member."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist
import shapely

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "independent_harbor_cphd_intake"),
                str(PUBLIC / "charleston_native_rd_trial")]
from intake import member, footprint, ARCHIVE, C
from ais_reference import extract_reference, crop_ais, stable_pings
from rules import match_count
from lock import spectrum_at

ARMS = ("true", "opposite", "shift16")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, receipt):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def point_xy(projection, points):
    x, y = projection.transform(np.array([v.lon for v in points]),
                                np.array([v.lat for v in points]))
    return np.column_stack([x, y])


def motion(frame, footprint_shape, clock, bracket, bank):
    center = pd.Timestamp(clock[1])
    row_groups, _ = crop_ais(frame, "sog", footprint_shape, center)
    ships = sorted(row_groups)
    ecef = Transformer.from_crs(4979, 4978, always_xy=True)
    stamp = bank["clock"] - bank["clock"].mean()
    scaled = stamp / np.dot(stamp, stamp)
    tx, rx, srp = (bank[k] for k in ("tx", "rx", "srp"))
    ref = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    frequency_axis = bank["doppler"]
    doppler_bin = frequency_axis[1] - frequency_axis[0]
    period = doppler_bin * len(frequency_axis)
    counts = Counter(eligible=0, physical_stronger=0, reversed_stronger=0, tied=0)
    for point in bracket:
        samples = stable_pings(row_groups[ships[point.reference_index]])
        early = [v for v in samples if v.time < center]
        late = [v for v in samples if center < v.time]
        if not early or not late:
            counts["no_bilateral_track"] += 1
            continue
        before, after = early[-1], late[0]
        speeds = (before.sog, after.sog, point.speed_kn)
        if any(v is None or not 1 <= v <= 50 for v in speeds):
            counts["speed_gate_ineligible"] += 1
            continue
        mean_report = (before.sog + after.sog) / 2
        if abs(point.speed_kn - mean_report) > max(3, 0.5 * mean_report):
            counts["speed_chord_disagreement"] += 1
            continue
        ground = np.array(ecef.transform(point.lon, point.lat, 0.0))
        chord = np.array(ecef.transform(after.lon, after.lat, 0.0)) - ecef.transform(before.lon, before.lat, 0.0)
        v = chord / ((after.time - before.time).value / 1.0e9)
        moved = ground + np.array([1, -1])[:, None, None] * stamp[None, :, None] * v
        tau = (np.linalg.norm(tx - moved, axis=2) + np.linalg.norm(rx - moved, axis=2) - ref) / C
        frequency = float(bank["sign"] * bank["carrier"]) * (tau @ scaled)
        separation = abs((frequency[0] - frequency[1] + period / 2) % period - period / 2)
        if separation < doppler_bin:
            counts["physical_signs_within_one_doppler_bin"] += 1
            continue
        powers = spectrum_at(bank["power"], frequency, tau.mean(axis=1),
                             frequency_axis, 2 * bank["range_m"] / C)
        if not np.all(np.isfinite(powers) & (powers > 0)):
            counts["one_or_both_queries_outside_observed_rd"] += 1
            continue
        counts["eligible"] += 1
        label = ("physical_stronger" if powers[0] > powers[1]
                 else "reversed_stronger" if powers[1] > powers[0] else "tied")
        counts[label] += 1
    return dict(common_water_bilateral_60s=len(bracket), native_doppler_bin_hz=float(doppler_bin),
                status="observed matched-site control" if counts["eligible"] else "unmeasured gate",
                counts=dict(counts))


def evaluate(scratch):
    path = HERE / "corrected_lock.json"
    sealed = json.loads(path.read_bytes())
    bank_path = scratch / "rank_bank.npz"
    source_path = HERE / "source.json"
    cfg = json.loads(source_path.read_bytes())
    for file, key in [
        (bank_path, "candidate_bank_sha256"), (source_path, "source_manifest_sha256"),
        (HERE / "RETRY_PROTOCOL_ZH.md", "protocol_sha256"),
        (HERE / "retry_lock.py", "lock_program_sha256")
    ]:
        if digest(file) != sealed[key]:
            raise ValueError(f"Blind lock digest mismatch: {file.name}")
    assert sealed["reference_read_before_lock"] is False
    outline, _ = footprint({"stac": cfg["provider_public_stac"]})
    tally = {"ais_body_bytes": 0}
    try:
        frame, receipt = member(cfg["date"], cfg["ais_compressed_absolute_start"]-105,
                               cfg["ais_compressed_bytes"], 1866376, cfg["ais_member_crc32"], tally)
    except Exception as error:
        write(HERE / "score_terminal.json",
              dict(status="independent AIS reread failed", kind=type(error).__name__,
                   blind_lock_sha256=digest(path), **tally, formal_confirmation_scored=False))
        raise
    assert len(frame) == cfg["ais_complete_rows"]
    groups, provenance = extract_reference(frame, "sog", outline, sealed["pvp_clock"])
    projection = Transformer.from_crs(4326, 32618, always_xy=True)
    compared, inside = {}, {}
    with np.load(bank_path, allow_pickle=False) as bank:
        domain = shapely.from_wkb(bank["domain_wkb"].tobytes())
        for role, points in groups.items():
            loc = point_xy(projection, points)
            keep = shapely.covers(domain, shapely.points(loc))
            inside[role] = [point for point, ok in zip(points, keep, strict=True) if ok]
            scores = {}
            for arm in ARMS:
                proposals = bank[arm]
                distance = cdist(loc[keep], proposals[:, 1:3])
                scores[arm] = {}
                for radius in (50, 120, 200):
                    hits = np.flatnonzero(np.any(distance <= radius, axis=0))
                    scores[arm][str(radius)] = {
                        "top20": match_count(distance[:, :20], radius),
                        "z4": match_count(distance[:, proposals[:, 0] >= 4], radius),
                        "all_peaks": match_count(distance, radius),
                        "first_rank": int(hits[0]+1) if len(hits) else None,
                    }
            compared[role] = dict(footprint=len(points), water_supported=len(inside[role]), arms=scores)
        moving = motion(frame, outline, sealed["pvp_clock"], inside["bracket_60s"], bank)
    write(HERE / "score.json", dict(
        blind_lock_sha256=digest(path), candidate_bank_sha256=digest(bank_path),
        public_ais_day=dict(**receipt, **tally, archive=ARCHIVE, receipt=provenance),
        static=compared, physical_motion_reversal=moving,
        complete_scene_truth_available=False, formal_confirmation_scored=False
    ))
    for role, v in compared.items():
        print(role, v["water_supported"], [v["arms"][a]["120"]["top20"] for a in ARMS], flush=True)
    print("physical motion reversal", moving, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    evaluate(parser.parse_args().scratch)

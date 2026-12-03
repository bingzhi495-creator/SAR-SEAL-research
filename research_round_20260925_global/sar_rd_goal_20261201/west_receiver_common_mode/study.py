"""Test pulse synchrony across widely separated guard ranges in ordinary Sentinel-1 VH crops."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.ndimage import median_filter

DATES = ("20200719", "20200724", "20200824", "20200910")
MAX_BURSTS = 16
BLOCK_CENTRES = np.array([48, 176, 336, 464])
BLOCKS = BLOCK_CENTRES[:, None] + np.arange(-8, 8)
VE = re.compile(r".*?-vh-.*?-VD_(\d+)_.*?rescaled\.npy", re.IGNORECASE)
WINDOW = 64
FLANK = 8
TOP = 8
DB_CUT = 3.
SHUFFLES = 255
SEED = 717920


def read_geometry(project, date, raw_path, count, chip_geometry):
    match = VE.fullmatch(raw_path.name)
    if not match:
        raise ValueError("unexpected VH crop name")
    meta = raw_path.with_name(f"DB_OPENSAR_VD_{match[1]}.xml")
    header = ElementTree.parse(meta).getroot()
    product = header.findtext("SARData/SARProduct")
    if product.split("_")[5][:8] != date:
        raise ValueError("crop outside selected ordinary day")
    safe = project / "engineering_local/safe_annotations"
    geo = chip_geometry.from_metadata(header, safe, (count, 512))
    swath = header.findtext("SARData/SLCSwath")
    first_row = int(header.findtext("ProcessingData/Corner_Coord/SARData_Line").split()[0])
    return geo, (product, swath, first_row // len(geo.first_valid))


def date_source(project, date):
    if date == DATES[0]:
        return project / "third_development_signal/additional/20200719/private/native"
    return project / "later_acquisitions" / date / "private/native"


def residual(signal):
    power = np.abs(signal)**2
    if not np.isfinite(power).all() or not (power > 0).all():
        return None
    db = 10 * np.log10(power)
    normalized = db - np.median(db, axis=0)
    block_level = np.median(normalized, axis=2)
    slow = median_filter(block_level, size=(2*FLANK + 1, 1), mode="nearest")
    return (block_level - slow)[FLANK : FLANK + WINDOW].T


def read_day(project, date, chip_geometry):
    paths = sorted(date_source(project, date).glob("*-vh-*-VD_*_rescaled.npy"))
    if not paths:
        raise ValueError("missing exact ordinary crop inputs")
    paths.sort(key=lambda path: sha256(f"{SEED}:{date}:{path.name}".encode()).digest())
    accepted = set()
    support = dict(files_available=len(paths), files_examined=0, distinct_bursts=0,
                   planned_windows=0, safe_valid_windows=0, finite_positive_windows=0)
    measurements = []
    for path in paths:
        if len(accepted) == MAX_BURSTS:
            break
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 512 or raw.dtype != np.complex64:
            raise ValueError("unexpected raw shape or dtype")
        support["files_examined"] += 1
        geo, burst = read_geometry(project, date, path, len(raw), chip_geometry)
        if burst in accepted:
            continue
        accepted.add(burst)
        n = WINDOW + 2*FLANK
        for left in range(0, len(raw)-n+1, n):
            support["planned_windows"] += 1
            t = np.arange(left, left+n)
            if not geo.valid(t[:, None, None], BLOCKS[None, :, :]).all():
                continue
            support["safe_valid_windows"] += 1
            out = residual(raw[t[:, None, None], BLOCKS[None, :, :]])
            if out is not None:
                measurements.append(out)
    support["distinct_bursts"] = len(accepted)
    support["finite_positive_windows"] = len(measurements)
    return support, np.asarray(measurements).reshape(-1, 4, WINDOW)


def top_tail(values):
    order = np.argsort(values, axis=-1, kind="stable")
    top = np.zeros(values.shape, dtype=bool)
    np.put_along_axis(top, order[..., -TOP:], True, axis=-1)
    return top


def events(mask, shifts):
    controls = [np.roll(block, int(k), axis=-1) for block, k in zip(mask.transpose(1, 0, 2), shifts)]
    three = controls[0] & controls[1] & controls[2]
    return np.array([three.sum(), (three & controls[3]).sum()], dtype=int)


def null_summary(values, observed):
    return {
        "median": float(np.median(values)),
        "q95": float(np.quantile(values, .95)),
        "max": int(values.max()),
        "replicates_at_least_observed": int(np.sum(values >= observed)),
    }


def timing_test(values, run_seed):
    if not len(values):
        return None
    rng = np.random.default_rng(run_seed)
    far_shifts = rng.integers(9, WINDOW-8, size=(SHUFFLES, 3))
    shifts = np.column_stack([np.zeros(SHUFFLES, int), far_shifts])
    held_only = shifts.copy()
    held_only[:, :3] = 0
    top = top_tail(values)
    result = {}
    for name, mask in (("fixed_top8", top), ("top8_and_3db", top & (values >= DB_CUT))):
        three, four = events(mask, [0, 0, 0, 0])
        disjoint = np.array([events(mask, s) for s in shifts])
        held = np.array([events(mask, s)[1] for s in held_only])
        result[name] = {
            "guard_hot_sample_counts": mask.sum(axis=(0, 2)).tolist(),
            "discovery_three_range_pulses": int(three),
            "discovery_windows_with_event": int(np.any(mask[:, :3].all(axis=1), axis=1).sum()),
            "held_same_time_four_range_pulses": int(four),
            "held_windows_with_event": int(np.any(mask.all(axis=1), axis=1).sum()),
            "shifted_discovery_pulses": null_summary(disjoint[:, 0], three),
            "all_shifted_four_range_pulses": null_summary(disjoint[:, 1], four),
            "held_only_shifted_four_range_pulses": null_summary(held, four),
        }
    return result


def run(project):
    sys.path.insert(0, str(project))
    from rc_geolocation import ChipGeometry

    days = {}
    pools = []
    for date in DATES:
        support, values = read_day(project, date, ChipGeometry)
        days[date] = {"support": support, "timing": timing_test(values, SEED + int(date))}
        print(date, support, flush=True)
        if date in DATES[2:]:
            pools.append(values)
    late = np.concatenate(pools)
    return {
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "source_description": "ordinary published, range-compressed and range-rescaled Sentinel-1 VH",
        "pulse_window": WINDOW, "flank_each_side": FLANK, "block_centres": BLOCK_CENTRES.tolist(),
        "columns_per_block": BLOCKS.shape[1], "seed": SEED, "null_replicates": SHUFFLES,
        "guard_db_cut": DB_CUT, "max_distinct_bursts_per_day": MAX_BURSTS,
        "dates": days,
        "late_pooled": {"windows": len(late), "timing": timing_test(late, SEED)},
        "detector_candidates_or_identities_read": False,
        "trained": False,
        "formal_confirmation_scored": False,
        "qualified_engineering_area_km2": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(run(args.project), indent=2) + "\n")


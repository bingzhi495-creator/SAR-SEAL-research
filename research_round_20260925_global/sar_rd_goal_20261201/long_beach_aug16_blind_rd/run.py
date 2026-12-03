"""Run the public Aug 16 episode. Run lock and score as separate processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import local

import numpy as np
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import shape
from shapely.ops import transform
from scipy.ndimage import binary_erosion
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "public_motion_rd_transfer"))
from measure import (MemoryPhaseFile, SPACING_M, alerts, geometry, read, save,
                     velocities, view_readout, water_mask)
from sample import calculate, metadata, pvp_array

INTAKE = HERE.parent / "long_beach_aug16_pvp_intake" / "intake.json"
PLAN = HERE / "PROTOCOL_ZH.md"
PULSES = 64
WINDOW_BINS = 16_384
SIGNAL_LIMIT = 3 * PULSES * WINDOW_BINS * 8
METADATA_LIMIT = 256 << 10
WRONG_BIN_SHIFT = 8
EPSG = 32611
ARMS = ("central_rd", "static_repeat", "true_rd", "rotated_velocity_90deg", "wrong_frequency_8bin", "early_only")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class ThreeWindowFile(MemoryPhaseFile):
    def __init__(self, url, signal_start):
        super().__init__(url)
        self.session.trust_env = False
        self.signal_start = signal_start
        self.signal_bytes = 0
        self.metadata_bytes = 0
        self.thread_state = local()

    def part(self, start, amount):
        if start >= self.signal_start:
            raise ValueError("Read signal only through the recorded subband layout")
        if start + amount > self.signal_start or self.metadata_bytes + amount > METADATA_LIMIT:
            raise ValueError("Insufficient metadata byte budget")
        data = super().part(start, amount)
        self.metadata_bytes += amount
        return data

    def signal_row(self, start):
        if not hasattr(self.thread_state, "session"):
            self.thread_state.session = requests.Session()
            self.thread_state.session.trust_env = False
        stop = start + WINDOW_BINS * 8 - 1
        headers = {"Range": f"bytes={start}-{stop}", "If-Match": self.etag, "Accept-Encoding": "identity"}
        with self.thread_state.session.get(self.url, headers=headers, stream=True,
                                           timeout=(8, 18), allow_redirects=False) as res:
            expected = f"bytes {start}-{stop}/{self.size}"
            assert res.status_code == 206 and res.headers.get("Content-Range") == expected
            assert res.headers.get("ETag") == self.etag
            data = res.raw.read(WINDOW_BINS * 8)
        assert len(data) == WINDOW_BINS * 8
        return np.frombuffer(data, dtype=">c8")


def exact_window(source, meta, first):
    channel, p = pvp_array(source, meta, first, PULSES)
    assert np.all(p["SIGNAL"] == 1) and np.all(np.diff(p["TxTime"]) > 0)
    assert all(np.isfinite(v).all() for v in p.values())
    assert np.all(p["FX2"] > p["FX1"]) and np.all(p["SCSS"] > 0)
    count = int(channel.findtext("NumSamples"))
    assert int(channel.findtext("NumVectors")) == 92_488 and count == 72_900
    assert int(channel.findtext("SignalArrayByteOffset")) == 0 and meta[4] == "CF8"
    row_size = 8 * count
    first_bin = (count - WINDOW_BINS) // 2
    offsets = [source.signal_start + (first + index) * row_size + first_bin * 8 for index in range(PULSES)]
    size = PULSES * WINDOW_BINS * 8
    if source.signal_bytes + size > SIGNAL_LIMIT:
        raise ValueError("Signal subband authorization would be exceeded")
    with ThreadPoolExecutor(max_workers=8) as pool:
        y = np.stack(list(pool.map(source.signal_row, offsets))).astype("complex128")
    source.signal_bytes += size
    p["SC0"] += first_bin * p["SCSS"]
    y *= p.get("AmpSF", np.ones(PULSES))[:, None]
    assert np.isfinite(y).all() and y.real.any() and y.imag.any()
    return y, p


def stac_shape(url):
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, stream=True, timeout=15, allow_redirects=False) as reply:
            assert reply.status_code == 200
            data = reply.raw.read(65_537)
            assert len(data) <= 65_536
    return shape(json.loads(data)["geometry"])


def in_water(mask, reproj, xyz):
    x, y, _ = reproj.transform(*np.moveaxis(xyz, -1, 0))
    return shapely.contains_xy(mask, x, y)


def overlap_count(a, b, radius=120.0):
    admissible = cdist(a[:, 1:], b[:, 1:]) <= radius
    i, j = linear_sum_assignment(~admissible)
    return int(admissible[i, j].sum())


def blind_lock(args, config):
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    from search import domain_geometry, ring_sum, score_grid

    receipt = args.outdir / "lock.json"
    cache = args.scratch / "locked_alerts.npz"
    assert not receipt.exists() and not cache.exists()
    args.scratch.mkdir(exist_ok=True, parents=True)
    args.outdir.mkdir(exist_ok=True, parents=True)
    for snapshot in config["water_geometry"]["archive_snapshots"]:
        tif = args.water_cache / f'tl_2024_{snapshot["county_fips"]}_areawater.zip'
        assert tif.is_file() and digest(tif) == snapshot["sha256"]
    water_ll, water_note = water_mask(args.water_cache, ("06037", "06059"))
    to_utm = Transformer.from_crs(4978, EPSG, always_xy=True)
    nad83_to_utm = Transformer.from_crs(4269, EPSG, always_xy=True)
    wgs_to_utm = Transformer.from_crs(4326, EPSG, always_xy=True)
    footprint = transform(wgs_to_utm.transform, stac_shape(config["stac"]))
    wet_geom = transform(nad83_to_utm.transform, water_ll).buffer(-20).intersection(footprint)
    assert wet_geom.is_valid and not wet_geom.is_empty
    shapely.prepare(wet_geom)
    source = ThreeWindowFile(config["cphd"], config["metadata"]["signal_block_start_byte"])
    try:
        meta = metadata(source)
        assert meta[2]["SIGNAL"][0] == source.signal_start
        assert meta[2]["SIGNAL"][1] == config["metadata"]["signal_block_size_bytes"]
        xyz, basis, active = geometry(meta[1])
        wet = active.copy()
        for dx in (-1, 1):
            for dy in (-1, 1):
                shifted = xyz + (dx * basis[0] + dy * basis[1]) * SPACING_M / 4
                wet &= in_water(wet_geom, to_utm, shifted)
        print(f"Public map and CPHD plane overlap: {int(wet.sum())} quarter-tested cells", flush=True)
        bank = velocities(basis)
        utc = datetime.fromisoformat(config["metadata"]["collection_start_utc"].replace("Z", "+00:00"))
        early_to_late = config["prelocked_64_vector_windows"]
        _, p_mid = pvp_array(source, meta, early_to_late[1]["start_vector_zero_based"], PULSES)
        epoch = float(p_mid["TxTime"].mean())
        points = xyz[wet]
        measured = []
        source_windows = []
        ray_wet = np.ones(len(points), bool)
        for number, window in enumerate(early_to_late):
            z, p = exact_window(source, meta, window["start_vector_zero_based"])
            print(f"Signal range {number + 1}/3 read, {source.signal_bytes} signal bytes", flush=True)
            spectrum = calculate(meta[3], z, p)
            del z
            first, mid, stop = map(float, (p["TxTime"][0], p["TxTime"].mean(), p["TxTime"][-1]))
            assert abs(first - window["first_tx_s"]) <= .000001 and abs(stop - window["last_tx_s"]) <= .000001
            source_windows.append(dict(first_vector=window["start_vector_zero_based"], timing=spectrum["aq"],
                first_middle_last_tx_utc=[(utc + timedelta(seconds=t)).isoformat() for t in (first, mid, stop)],
                doppler_cell_spacing_hz=float(np.diff(spectrum["doppler_hz"])[0])))
            real = view_readout(points, bank, epoch, p, spectrum, meta[3])
            measured.append(real)
            for v in bank:
                ray_wet &= in_water(wet_geom, to_utm, points + (mid - epoch) * v)
            if number == 2:
                spectrum["power"] = np.roll(spectrum["power"], -WRONG_BIN_SHIFT, axis=0)
                wrong = view_readout(points, bank, epoch, p, spectrum, meta[3])
            print(f"Window {number + 1}/3 projected", flush=True)
        assert source.signal_bytes == SIGNAL_LIMIT
        common = wet.copy()
        common[wet] &= ray_wet & np.logical_and.reduce([
            np.all(np.isfinite(view) & (view > 0), axis=0) for view in (*measured, wrong)])
        count = ring_sum(common.astype("i4"))
        core_seed = common & (count >= 36) & binary_erosion(active, structure=np.ones((3, 3), bool))

        def score(view):
            values = np.full((len(bank), *wet.shape), np.nan, "f4")
            values[:, wet] = view
            return np.stack([score_grid(image, common, core_seed, count) for image in values])

        early_q, middle_q, late_q = [score(a) for a in measured]
        wrong_q = score(wrong)
        core = core_seed & np.logical_and.reduce([np.all(np.isfinite(q), axis=0)
                                                  for q in (early_q, middle_q, late_q, wrong_q)])
        earlier = np.minimum(early_q, middle_q)
        chosen = earlier.argmax(axis=0)
        rotate = np.r_[0, np.roll(np.arange(1, 9), -2), np.roll(np.arange(9, 17), -2)]

        def take(table, ind):
            return np.take_along_axis(table, ind[None], axis=0)[0]

        best = take(earlier, chosen)
        fields = dict(central_rd=middle_q[0], static_repeat=np.minimum(earlier[0], late_q[0]),
                      true_rd=np.minimum(best, take(late_q, chosen)),
                      rotated_velocity_90deg=np.minimum(best, take(late_q, rotate[chosen])),
                      wrong_frequency_8bin=np.minimum(best, take(wrong_q, chosen)), early_only=best)
        x, y, _ = to_utm.transform(*np.moveaxis(xyz, -1, 0))
        xy = np.stack((x, y), axis=-1)
        domain, area = domain_geometry(xy, core)
        assert area > 0 and domain.is_valid
        candidates = {name: alerts(fields[name], core, xy) for name in ARMS}
        with cache.open("xb") as stream:
            np.savez_compressed(stream, domain_wkb=np.frombuffer(shapely.to_wkb(domain), dtype="u1"), **candidates)
        totals = {k: dict(candidates=len(a), top20=min(20, len(a)), above_z4=int(np.sum(a[:, 0] >= 4)))
                  for k, a in candidates.items()}
        overlaps = {k: overlap_count(candidates["true_rd"][:20], candidates[k][:20])
                    for k in ARMS if k != "true_rd"}
        lock = dict(scene=config["scene"], cphd=config["cphd"], provider_etag=source.etag,
                    acquisition_size_bytes=source.size, metadata_bytes=source.metadata_bytes, signal_bytes=source.signal_bytes,
                    subband_bins_per_vector=WINDOW_BINS, subband_first_bin_zero_based=(72_900 - WINDOW_BINS) // 2,
                    initial_full_band_timeout_and_diag_signal_upper_bound_bytes=37_324_800 + 2 * 262_144,
                    combined_signal_upper_bound_bytes=source.signal_bytes + 37_324_800 + 2 * 262_144,
                    source_windows=source_windows, planar_step_m=SPACING_M, common_core_centers=int(core.sum()),
                    measured_common_before_ring=int(common.sum()), wet_quarter_test_centers=int(wet.sum()),
                    water_intersection_before_measured_support_km2=wet_geom.area / 1e6,
                    common_core_area_km2=area / 1e6, official_water_archive=water_note,
                    chosen_nonzero_velocity_core_centers=int(np.sum(core & (chosen != 0))),
                    false_doppler_shift_bins=WRONG_BIN_SHIFT, top20_overlap_with_true_rd_at_120m=overlaps,
                    same_core_all_arms=True, summaries=totals, candidate_lock_sha256=digest(cache),
                    protocol_sha256=digest(PLAN), intake_sha256=digest(INTAKE),
                    reference_read_during_lock=False, formal_confirmation_scored=False)
        with receipt.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(lock, indent=2, allow_nan=False) + "\n")
        print(f"Sealed {int(core.sum())} common cells, area {area / 1e6:.6f} km2", flush=True)
    finally:
        source.close()


def score_locked(args, config):
    from score_motion import daily_rows, match, references, stamp

    receipt = args.outdir / "lock.json"
    result_path = args.outdir / "results.json"
    assert not result_path.exists()
    lock = read(receipt)
    bank = args.scratch / "locked_alerts.npz"
    assert lock["candidate_lock_sha256"] == digest(bank) and not lock["reference_read_during_lock"]
    assert lock["protocol_sha256"] == digest(PLAN) and lock["intake_sha256"] == digest(INTAKE)
    with np.load(bank, allow_pickle=False) as obj:
        domain = shapely.from_wkb(obj["domain_wkb"].tobytes())
        arms = {k: obj[k] for k in ARMS}
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)
    geo = Transformer.from_crs(4326, EPSG, always_xy=True)
    radar = config["metadata"]
    start = stamp(radar["collection_start_utc"])
    full = (start + radar["first_pvp_tx_elapsed_s"], start + radar["last_pvp_tx_elapsed_s"])
    clocks = tuple(map(stamp, lock["source_windows"][1]["first_middle_last_tx_utc"]))
    bounds = stac_shape(config["stac"]).bounds
    rows, source = daily_rows("2025-08-16", clocks[1], bounds)
    assert source["zip_crc32"] == config["reference"]["member_crc32_hex"]
    assert source["parsed_member_rows"] == config["reference"]["member_rows"]
    groups = references(rows, clocks, full)
    result = {}
    for key, positions in groups.items():
        ll = np.asarray(positions).reshape(-1, 2)
        in_support = shapely.intersects_xy(domain, *geo.transform(*ll.T))
        eligible = ll[in_support]
        result[key] = dict(eligible=len(eligible),
            top20={arm: match(eligible, a[:20], to_ll) for arm, a in arms.items()})
    save(result_path, dict(scene=config["scene"], blind_lock_sha256=digest(receipt),
        reference_source=source, reference_started_after_candidate_lock=True, references=result,
        full_scene_false_alarm_and_recall_available=False, formal_confirmation_scored=False))
    print("Scorable references", {k: v["eligible"] for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "score"))
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=HERE)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--water-cache", type=Path)
    args = parser.parse_args()
    if args.mode == "lock":
        assert args.project is not None and args.water_cache is not None
        blind_lock(args, read(INTAKE))
    else:
        score_locked(args, read(INTAKE))

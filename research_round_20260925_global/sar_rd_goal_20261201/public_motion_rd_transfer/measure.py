"""Freeze a three-window velocity-confirmation search from bounded public CPHD."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from pyproj import Transformer
import requests
from scipy.ndimage import maximum_filter, binary_erosion
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, shape

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_history_rd"))
from sample import C, PublicFile, calculate, metadata, read_window
from water import water_mask

SPACING_M = 24.
FRACTIONS = (.18, .50, .82)
BYTE_LIMIT = 150 << 20
CHUNK = 6 << 20
CHANNELS = ("central_rd", "static_repeat", "velocity_confirm", "reverse_confirm", "unconfirmed_search")


def read(path):
    return json.loads(path.read_bytes())


def save(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf8")


class MemoryPhaseFile(PublicFile):
    """Issue only exact ETag-bound ranges with an aggregate in-memory budget."""

    def part(self, start, amount):
        if amount <= 0 or not 0 <= start or self.total_read + amount > BYTE_LIMIT:
            raise ValueError("CPHD bounded read budget exceeded")
        parts = []
        for a in range(start, start + amount, CHUNK):
            b = min(start + amount, a + CHUNK) - 1
            headers = {"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"}
            if self.etag is not None:
                headers["If-Match"] = self.etag
            for attempt in range(3):
                try:
                    with self.session.get(self.url, params={"verify_bytes": f"{a}-{b}"},
                                          headers=headers, stream=True, allow_redirects=False,
                                          timeout=(12, 40)) as response:
                        response.raise_for_status()
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                             response.headers.get("Content-Range", ""))
                        if not match or response.status_code != 206 or tuple(map(int, match.groups()[:2])) != (a, b):
                            raise ValueError("Expected exactly the requested CPHD byte interval")
                        size, tag = int(match[3]), response.headers.get("ETag")
                        if not tag or b >= size or (self.etag and (tag, size) != (self.etag, self.size)):
                            raise ValueError("Unstable or invalid CPHD byte-range object")
                        chunk = response.raw.read(b - a + 2)
                        if len(chunk) != b - a + 1:
                            raise ValueError("Short CPHD interval")
                        self.etag, self.size = tag, size
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
            self.total_read += len(chunk)
            parts.append(chunk)
        return b"".join(parts)


def geometry(xml):
    rec = xml.find("SceneCoordinates")
    def terms(node, fields):
        return np.array([float(node.findtext(k)) for k in fields])

    basis = np.stack([terms(rec.find("ReferenceSurface/Planar/" + name), ("X", "Y", "Z"))
                      for name in ("uIAX", "uIAY")])
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=2e-5)
    origin = terms(rec.find("IARP/ECF"), ("X", "Y", "Z"))
    box = rec.find("ImageArea")
    lo, hi = [terms(box.find(k), ("X", "Y")) for k in ("X1Y1", "X2Y2")]
    axes = [np.arange(a + SPACING_M / 2, b, SPACING_M) for a, b in zip(lo, hi)]
    xx, yy = np.meshgrid(*axes)
    outline = box.findall("Polygon/Vertex")
    active = (shapely.contains_xy(Polygon([terms(v, ("X", "Y")) for v in outline]), xx, yy)
              if outline else np.ones_like(xx, bool))
    return np.stack((xx, yy), axis=-1) @ basis + origin, basis, active


def companion_footprint(spec):
    if "gec_catalogue_item" not in spec:
        return None
    geometries = []
    with requests.Session() as session:
        session.auth = lambda request: request
        for field in ("catalogue_item", "gec_catalogue_item"):
            with session.get(spec[field], stream=True, timeout=(10, 25), allow_redirects=False) as response:
                response.raise_for_status()
                raw = response.raw.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise ValueError("STAC document exceeded the size cap")
            geometries.append(shape(json.loads(raw)["geometry"]))
    overlap = geometries[0].intersection(geometries[1])
    if overlap.is_empty or not overlap.is_valid:
        raise ValueError("No usable official CPHD and GEC intersection")
    return overlap


def velocities(basis):
    angle = np.arange(8) * (np.pi / 4)
    octants = np.column_stack((np.cos(angle), np.sin(angle)))
    return np.vstack((np.zeros((1, 2)), 5 * octants, 10 * octants)) @ basis


def spectrum_at(rd_power, frequency, delay, f_axis, t_axis):
    c = (delay - t_axis[0]) / (t_axis[1] - t_axis[0])
    lo = np.floor(c).astype(np.int64)
    valid = (lo >= 0) & (lo < len(t_axis) - 1)
    j = lo.clip(0, len(t_axis) - 2)
    rem = c - lo
    f = ((frequency - f_axis[0]) / (f_axis[1] - f_axis[0])) % len(f_axis)
    i = np.floor(f).astype(np.int64) % len(f_axis)
    gap = f - np.floor(f)
    after = (i + 1) % len(f_axis)
    p = rd_power[i, j] * (1 - rem) + rd_power[i, j + 1] * rem
    q = rd_power[after, j] * (1 - rem) + rd_power[after, j + 1] * rem
    return np.where(valid, (1 - gap) * p + gap * q, np.nan)


def view_readout(points, bank, epoch, pvp, spectrum, sign):
    stamp = pvp["TxTime"]
    centered = stamp - stamp.mean()
    scaled = centered / np.dot(centered, centered)
    tx, rx, srp = (pvp[k] for k in ("TxPos", "RcvPos", "SRPPos"))
    ref = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    power = np.empty((len(bank), len(points)), dtype="f4")
    wavelength_factor = sign * spectrum["centered_carrier_hz"]
    for k, velocity in enumerate(bank):
        motion = (stamp - epoch)[:, None] * velocity
        moved_tx, moved_rx = tx - motion, rx - motion
        for first in range(0, len(points), 512):
            sl = slice(first, first + 512)
            local = points[sl, None, :]
            tau = (np.linalg.norm(moved_tx - local, axis=2)
                   + np.linalg.norm(moved_rx - local, axis=2) - ref) / C
            frequency = wavelength_factor * (tau @ scaled)
            power[k, sl] = spectrum_at(spectrum["power"], frequency, tau.mean(axis=1),
                                       spectrum["doppler_hz"], 2 * spectrum["relative_range_m"] / C)
    return power


def opposite_indices():
    return np.r_[0, np.roll(np.arange(1, 9), 4), np.roll(np.arange(9, 17), 4)]


def select_branches(scores):
    """The final window is never used to select the velocity."""
    assert scores.shape[:2] == (3, 17)
    early = np.minimum(scores[0], scores[1])
    chosen = early.argmax(axis=0)
    opposite = opposite_indices()
    take = lambda table, indices: np.take_along_axis(table, indices[None], axis=0)[0]
    best = take(early, chosen)
    arms = {
        "central_rd": scores[1, 0],
        "static_repeat": np.min(scores[:, 0], axis=0),
        "velocity_confirm": np.minimum(best, take(scores[2], chosen)),
        "reverse_confirm": np.minimum(best, take(scores[2], opposite[chosen])),
        "unconfirmed_search": best,
    }
    return arms, chosen


def alerts(score, core, xy):
    peak = core & np.isfinite(score) & (score > 0)
    peak &= score == maximum_filter(score, 3, mode="constant", cval=-np.inf)
    rows, cols = np.nonzero(peak)
    values, coords = score[peak], xy[peak]
    tree = cKDTree(coords)
    selected, excluded = [], set()
    for i in np.lexsort((cols, rows, -values)):
        if i not in excluded:
            selected.append(i)
            excluded.update(tree.query_ball_point(coords[i], 120.))
    return np.column_stack((values, coords))[selected]


def supported_scores(cube, valid, active, ring_sum, score_grid, allow_fallback):
    if allow_fallback:
        available = np.all(valid, axis=0)
        shared = available & available[opposite_indices()]
    else:
        common = np.all(valid, axis=(0, 1))
        shared = np.broadcast_to(common, cube.shape[1:])
    inside = binary_erosion(active)
    masks = []
    for k, water in enumerate(shared):
        count = ring_sum(water.astype("i4"))
        masks.append((water, water & (count >= 36) & inside, count))
    scored = np.stack([np.stack([score_grid(image, *region) for image, region in zip(view, masks, strict=True)])
                       for view in cube])
    if allow_fallback:
        observed = np.all(np.isfinite(scored), axis=0)
        admissible = observed & observed[opposite_indices()]
        scored = np.where(admissible[None], scored, -np.inf)
        core = admissible[0]
    else:
        core = masks[0][1] & np.all(np.isfinite(scored), axis=(0, 1))
        admissible = np.broadcast_to(core, cube.shape[1:])
    return scored, core, admissible


def lock(spec, root, water_cache, scratch, outdir, allow_fallback=False, both=False):
    sys.path.insert(0, str(root / "denmark_rd_blind_search"))
    from search import domain_geometry, ring_sum, score_grid

    source = MemoryPhaseFile(spec["CPHD"])
    try:
        meta = metadata(source)
        xyz, basis, active = geometry(meta[1])
        ll = Transformer.from_crs(4978, 4269, always_xy=True)
        overlap = companion_footprint(spec)
        if overlap is not None:
            wgs = Transformer.from_crs(4978, 4326, always_xy=True)
            lon, lat, _ = wgs.transform(*np.moveaxis(xyz, -1, 0))
            active &= shapely.contains_xy(overlap, lon, lat)
        water, water_note = water_mask(water_cache, tuple(spec["counties"]))
        wet = active.copy()
        for a in (-1, 1):
            for b in (-1, 1):
                probe = xyz + (a * basis[0] + b * basis[1]) * SPACING_M / 4
                lon, lat, _ = ll.transform(*np.moveaxis(probe, -1, 0))
                wet &= shapely.contains_xy(water, lon, lat)
        bank = velocities(basis)
        views, clock, sources, ray_water = {}, {}, {}, {}
        pulse_count = spec.get("pulse_count", 64)
        signal, middle_pvp, first = read_window(source, meta, rank_fraction=FRACTIONS[1],
                                                pulse_count=pulse_count)
        epoch = float(middle_pvp["TxTime"].mean())
        utc = datetime.fromisoformat(meta[1].findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        utc += timedelta(seconds=spec.get("verified_clock_offset_seconds", 0.))
        for j in (1, 0, 2):
            if j == 1:
                pvp = middle_pvp
            else:
                signal, pvp, first = read_window(source, meta, rank_fraction=FRACTIONS[j], pulse_count=pulse_count)
            spectrum = calculate(meta[3], signal, pvp)
            views[j] = view_readout(xyz[wet], bank, epoch, pvp, spectrum, meta[3])
            start, end = map(float, pvp["TxTime"][[0, -1]])
            clock[j] = (start, float(pvp["TxTime"].mean()), end)
            sources[j] = dict(first_vector=first, pulses=len(signal), timing=spectrum["aq"],
                              transmit_utc=[(utc + timedelta(seconds=t)).isoformat() for t in clock[j]])
            dt = clock[j][1] - epoch
            ray_water[j] = []
            for v in bank:
                lon, lat, _ = ll.transform(*(xyz[wet] + dt * v).T)
                ray_water[j].append(shapely.contains_xy(water, lon, lat))
            print("Read window", j, "bytes", source.total_read, flush=True)
        for j in (0, 1):
            assert clock[j][2] < clock[j + 1][0]
        cube = np.full((3, len(bank), *wet.shape), np.nan, dtype="f4")
        valid = np.zeros_like(cube, dtype=bool)
        for j, view in views.items():
            cube[j][:, wet] = view
            valid[j][:, wet] = ray_water[j]
        valid_motion = np.all(valid, axis=(0, 1))
        valid &= np.isfinite(cube) & (cube > 0)
        common = np.all(valid, axis=(0, 1))
        configs = [(allow_fallback, scratch, outdir)]
        if both:
            configs = [(False, scratch / "original", outdir / "original"),
                       (True, scratch / "fallback", outdir / "fallback")]
        for fallback, cache, dest in configs:
            scores, core, available = supported_scores(cube, valid, active, ring_sum, score_grid, fallback)
            fields, selected = select_branches(scores)
            trans = Transformer.from_crs(4978, int(spec["epsg"]), always_xy=True)
            x, y, _ = trans.transform(*np.moveaxis(xyz, -1, 0))
            xy = np.stack((x, y), axis=-1)
            domain, area = domain_geometry(xy, core)
            assert area > 0 and domain.is_valid
            cache.mkdir(exist_ok=True, parents=True)
            out = cache / "locked_alerts.npz"
            candidates = {name: alerts(score, core, xy) for name, score in fields.items()}
            with out.open("xb") as stream:
                np.savez_compressed(stream, domain_wkb=np.frombuffer(shapely.to_wkb(domain), dtype="u1"),
                                    **candidates)
            print("Measured water cells", int(core.sum()), "area", area / 1e6, flush=True)
            dest.mkdir(parents=True, exist_ok=True)
            record = dict(case=spec["case"], CPHD=spec["CPHD"], source_etag=source.etag,
                                         source_object_bytes=source.size, source_bytes_read=source.total_read,
                                         windows=[sources[j] for j in range(3)], common_look_cells=int(core.sum()),
                                         distinct_pulse_windows=True, planar_step_m=SPACING_M,
                                         mapped_water_quarters=int(wet.sum()), all_velocity_water_cells=int(valid_motion.sum()),
                                         common_measured_before_ring=int(common.sum()), searched_area_km2=area / 1e6,
                                         water_inputs=water_note, extreme_budget=int(area // 1e9),
                                         track_select_no_late_labels=True, fitted_from_first_two_windows_only=True,
                                         reference_read=False, formal_confirmation_scored=False,
                                         native_shape=list(wet.shape), locked_npz_sha256=sha256(out.read_bytes()).hexdigest(),
                                         nonzero_selected_on_core=int(np.sum(core & (selected > 0))),
                                         proposals={k: dict(candidates=len(v), cutoff4=int(np.sum(v[:, 0] >= 4)))
                                                    for k, v in candidates.items()})
            if overlap is not None:
                record.update(companion_stac_overlap=True,
                              verified_clock_offset_seconds=spec["verified_clock_offset_seconds"])
            if fallback:
                record.update(posthoc_support_diagnostic=(overlap is None), static_fallback=True,
                              motion_eligible_centers=int(np.sum(core & available[1:].any(axis=0))),
                              original_common_core_floor_is_not_enforced=True)
            save(dest / "lock.json", record)
    finally:
        source.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("water_cache", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    alternatives = parser.add_mutually_exclusive_group()
    alternatives.add_argument("--support-aware", action="store_true")
    alternatives.add_argument("--both", action="store_true")
    a = parser.parse_args()
    lock(read(a.source), a.project, a.water_cache, a.scratch, a.output_dir, a.support_aware, a.both)

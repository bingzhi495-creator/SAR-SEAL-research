"""Measure paired residual Doppler spectra in ordinary historical Sentinel-1 echo."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "october_coherent_rd"))
import project_complex as c
sys.path.insert(0, str(HERE.parent / "scandinavia_peak_correspondence"))
from measure import Tile, cohort
sys.path.insert(0, str(c.ROOT / "range_grid_validation"))
from range_support import prescription
from validate_grid import GPS_AT_REF as GPS_APRIL, PRIVATE as APRIL_XML

DAYS = ("20240403", "20241026")
OFFSETS = np.array([[1440., 0.], [0., 1440.], [-1440., 0.], [0., -1440.]])
WIDTHS = {128: (2, 16), 64: (1, 8)}
MODES = ("near_zero", "shift_minus", "shift_plus")


@lru_cache(maxsize=12)
def instrument(day, group, suffix):
    if day == DAYS[0]:
        archive = c.ROOT / "denmark_iw3_repeat/private" / str(group)
        packets = c.read(archive / "timing.json")
        xml, = APRIL_XML.glob(f"*{suffix}.xml")
        annotation = ET.parse(xml)
        rule = prescription(group, annotation, packets)
        t = np.array([r["coarse_time"]+r["fine_time"]-GPS_APRIL for r in packets])
        rc = np.load(archive / "native_rc.npy", mmap_mode="r", allow_pickle=False)
        origin, f_s, range_zero = rule["raw_origin"], rule["fs"], rule["origins"]["physical_nominal"]
        fc = float(annotation.findtext(".//radarFrequency"))
        assert rc.shape == (1410, rule["n"]) and rc.dtype == np.complex64
    else:
        packets, t, clock, _, rc = c.group_info(group)
        rows = c.read(c.ROOT / "october_independent_pass/product_xml.json")["sources"]
        row, = [r for r in rows if r["member"] == "annotation/iw-vv.xml" and r["product"].endswith(suffix)]
        xml = c.OLD / "official_xml" / row["product"] / "annotation_vv.xml"
        cfg = c.geo(packets, xml, xml.parent / "manifest.safe")
        origin, f_s, range_zero = clock["origin"], cfg["fs"], cfg["physical_range_origin_s"]
        fc = cfg["carrier_hz"]
    assert len(t) == 1410 and np.all(np.diff(t) > 0)
    return t, rc, origin, f_s, range_zero, fc


def prepare_tapes(xyz, day, group, suffix, orbit):
    t, rc, origin, fs, range_zero, fc = instrument(day, group, suffix)
    center = len(t)//2
    tapes = []
    for middle in (center-256, center+256):
        indices = np.arange(middle-64, middle+64)
        tau, _ = c.geometry(xyz, t[indices], origin, orbit, fc)
        samples, valid = c.interpolation(rc, indices, (tau-range_zero)*fs)
        compensated = samples * np.exp(2j*np.pi*fc*(tau-tau[:, 64:65]))
        tapes.append((compensated, valid.all(axis=1)))
    return (np.stack([a for a, _ in tapes], axis=1),
            np.stack([v for _, v in tapes], axis=1).all(axis=1),
            1/float(np.median(np.diff(t))))


def candidate_tiles(manifest, cache, day):
    by_group = defaultdict(list)
    for entry in manifest["parts"]:
        g = entry["group"]
        for p in entry["parts"]:
            if not p["searched_cells"]:
                continue
            short = p["part"] if day == DAYS[0] else p["suffix"]
            filename = f"{g}_12_{short}" if day == DAYS[0] else short
            by_group[g].append((short, Tile(cache / str(g) / f"sea_{filename}.npz", p["searched_cells"])))
    return by_group


def locate(ground, apparent, t, exclusion):
    points = np.stack([ground, apparent])
    primary = [t.window(x) for x in points]
    if any(x is None for x in primary):
        return None
    places = [points]
    focused = [[entry[1][12] for entry in primary]]
    for offset in OFFSETS:
        controls = points + offset
        if np.any(exclusion.query(controls)[0] < 600):
            continue
        windows = [t.window(x, exclusion) for x in controls]
        if any(w is None for w in windows):
            continue
        places.append(controls)
        focused.append([w[1][12] for w in windows])
    if len(places) < 3:
        return None
    return np.stack(places), np.asarray(focused)


def collect_cases(day):
    refs, sites, manifest, cache = cohort(day)
    tiles = candidate_tiles(manifest, cache, day)
    known = defaultdict(list)
    for observations in refs.values():
        for group, pt in observations.items():
            known[group].append(pt)
    for book in sites.values():
        for site in book:
            known[site.group].append(site.project_delta(site.delta(site.en)))
    exclusion = {g:cKDTree(v) for g, v in known.items()}
    proj = Transformer.from_crs(32633 if day == DAYS[0] else 3035, 4326, always_xy=True)
    cart = Transformer.from_crs(4979, 4978, always_xy=True)
    matters = Counter()
    cases, rates = [], []
    for key, ref in refs.items():
        observations = sites.get(key, [])
        if not observations:
            matters["no_two_sided_velocity"] += 1
            continue
        result = None
        error = "no_joint_supported_tile_and_controls"
        for site in sorted(observations, key=lambda a:a.utc):
            group = site.group
            apparent = site.project_delta(site.delta(site.en))
            for suffix, tile in sorted(tiles[group]):
                found = locate(ref[group], apparent, tile, exclusion[group])
                if found is None:
                    continue
                positions, focused = found
                flat = positions.reshape(-1, 2)
                lon, lat = proj.transform(*flat.T)
                xyz = np.column_stack(cart.transform(lon, lat, np.zeros(len(flat))))
                tapes, valid, rate = prepare_tapes(xyz, day, group, suffix, site.orbit)
                valid = valid.reshape(-1, 2).all(axis=1)
                if not valid[0] or valid.sum() < 3:
                    error = "insufficient_native_range_support"
                    continue
                result = tapes.reshape(-1, 2, 2, 128)[valid], focused[valid]
                rates.append(rate)
                break
            if result is not None:
                break
        if result is None:
            matters[error] += 1
        else:
            cases.append(result)
            matters["admitted"] += 1
    assert sum(matters.values()) == len(refs) and len(cases) == matters["admitted"]
    return cases, matters, rates


def spectral_features(z, size):
    power = {}
    margin, shift = WIDTHS[size]
    selected = z[..., (128-size)//2:(128+size)//2] * np.hanning(size)
    fft = np.abs(np.fft.fft(selected, axis=-1))**2
    total = fft.sum(axis=-1)
    np.testing.assert_allclose(total, size * np.sum(np.abs(selected)**2, axis=-1), rtol=1e-12)
    assert (total > 0).all()
    for mode, center in zip(MODES, (0, -shift, shift)):
        k = np.arange(center-margin, center+margin+1)
        fraction = fft[..., k % size].sum(axis=-1)/total
        power[mode] = fraction
        assert (fraction >= 0).all() and (fraction <= 1).all()
        # Direct DFT on both apertures of the first reference in both coordinates.
        basis = np.exp(-2j*np.pi*k[:, None]*np.arange(size)/size)
        trial = np.abs(selected[0] @ basis.T)**2
        np.testing.assert_allclose(trial, fft[0][..., k % size], rtol=1e-10)
    power["total_db"] = 10*np.log10(total / (size*np.linalg.norm(np.hanning(size))**2))
    return power


def summarize(groups):
    ship = np.array([v[0] for v in groups])
    sea = np.array([v[1:].mean() for v in groups])
    delta = ship-sea
    ranks = [np.mean((v[1:] < v[0]) + .5*(v[1:] == v[0])) for v in groups]
    return dict(median_ship=float(np.median(ship)), median_control=float(np.median(sea)),
                median_paired_difference=float(np.median(delta)), mean_percentile=float(np.mean(ranks)),
                paired_positive=int((delta>1e-12).sum()), paired_tied=int((abs(delta)<=1e-12).sum()),
                paired_negative=int((delta < -1e-12).sum()))


def run(day):
    cases, enrollment, prf = collect_cases(day)
    features = {size:[spectral_features(z, size) for z, _ in cases] for size in WIDTHS}
    results = {}
    for column, name in enumerate(("report_ground", "motion_apparent")):
        by_length = {}
        for size, feature in features.items():
            by_length[str(size)] = {}
            for mode in MODES:
                bands = [d[mode][:, column] for d in feature]
                by_length[str(size)][mode] = {
                    "both_minimum":summarize([b.min(axis=-1) for b in bands]),
                    "two_mean":summarize([b.mean(axis=-1) for b in bands]),
                    "earlier":summarize([b[:, 0] for b in bands]),
                    "later":summarize([b[:, 1] for b in bands]),
                }
            by_length[str(size)]["rd_total_power_db"] = summarize(
                [d["total_db"][:, column].mean(axis=-1) for d in feature])
        results[name] = dict(window_length=by_length, focused_power_db=summarize(
            [10*np.log10(focus[:, column]) for _, focus in cases]))
    report = dict(day=day, registered_references=sum(enrollment.values()), enrollment=enrollment,
        controls_per_reference=Counter(len(z)-1 for z, _ in cases),
        total_paired_controls=sum(len(z)-1 for z,_ in cases),
        pulse_center_offsets=[-256,256], primary_128_hz_per_bin=[float(min(prf)/128),float(max(prf)/128)],
        dft_and_parseval_checks="all enrolled cases", results=results)
    c.write(HERE / f"results_{day}.json", report)
    print(day, dict(enrollment), "controls", report["total_paired_controls"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day", choices=DAYS)
    run(p.parse_args().day)

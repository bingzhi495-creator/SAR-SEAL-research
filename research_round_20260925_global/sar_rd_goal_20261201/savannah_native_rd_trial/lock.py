"""Lock the Savannah public CPHD power rankings before reading independent AIS."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.ndimage import binary_erosion
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

from rules import paired_scores
from parallel_ranges import ParallelPhase

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
PROTOCOL = HERE / "PROTOCOL_ZH.md"
CLOCK = PUB / "capella_civil_ais_intake/native_clock.json"
PRODUCT = "CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341"
WIDTHS = (64, 128, 256)
VELOCITIES = np.array([0., -2., 2., -4., 4., -6., 6.])
STATIC = tuple(f"n{n}_{k}" for n in WIDTHS for k in ("true", "opposite", "shift16"))
ARMS = (*STATIC, "split_static", "split_same_offset", "split_reverse_offset")
DOMAINS = ("mixed", "water")
LIMIT = 22 << 20
GRID = 24


def read_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, row):
    with path.open("x", encoding="utf8") as stream:
        json.dump(row, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def source_footprint(clock):
    rows = []
    total = 0
    with requests.Session() as session:
        session.trust_env = False
        for key in ("cphd_stac", "gec_stac"):
            with session.get(clock[key], stream=True, timeout=(12, 25), allow_redirects=False) as response:
                response.raise_for_status()
                raw = response.raw.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise ValueError("Catalogue exceeds the bounded metadata read")
                rows.append(json.loads(raw))
                total += len(raw)
    assert rows[0]["id"] == clock["product_id"]
    assert rows[0]["properties"]["capella:collect_id"] == rows[1]["properties"]["capella:collect_id"]
    foot = shape(rows[0]["geometry"]).intersection(shape(rows[1]["geometry"]))
    assert foot.is_valid and not foot.is_empty
    return foot, total


def query_geometry(points, pvp, carrier, sign, c):
    """Static range and first-order Doppler for the exact measured PVP geometry."""
    t = pvp["TxTime"] - pvp["TxTime"].mean()
    slope = t / (t @ t)
    tx, rx, srp = (pvp[key] for key in ("TxPos", "RcvPos", "SRPPos"))
    reference = np.linalg.norm(tx - srp, axis=1) + np.linalg.norm(rx - srp, axis=1)
    delay = np.empty(len(points))
    freq = np.empty(len(points))
    for first in range(0, len(points), 512):
        sl = slice(first, first + 512)
        loc = points[sl, None]
        tau = (np.linalg.norm(tx-loc, axis=-1) + np.linalg.norm(rx-loc, axis=-1) - reference) / c
        delay[sl] = tau.mean(axis=1)
        freq[sl] = sign * carrier * (tau @ slope)
    return freq, delay


def split_queries(points, spectrum, pvp, sign, c, interp):
    carrier = spectrum["centered_carrier_hz"]
    hz, delays = spectrum["doppler_hz"], 2 * spectrum["relative_range_m"] / c
    freq, geometric = query_geometry(points, pvp, carrier, sign, c)
    frequencies = 2 * carrier * VELOCITIES / c
    values = np.stack([interp(spectrum["power"], freq + h, geometric, hz, delays) for h in frequencies])
    return values


def rank_domain(values, split_values, active, water_coords, locations, aliased, ring_sum, score_grid, alerts):
    rows, cols = np.nonzero(active)
    span = (slice(max(0, rows.min()-7), min(active.shape[0], rows.max()+8)),
            slice(max(0, cols.min()-7), min(active.shape[1], cols.max()+8)))
    rc = rows-span[0].start, cols-span[1].start
    size = tuple(s.stop-s.start for s in span)
    physical = np.logical_and.reduce([np.all(np.isfinite(a) & (a > 0), axis=0)
                                      for a in (values, *split_values)])
    valid = np.zeros(size, dtype=bool)
    valid[rc] = physical & water_coords
    count = ring_sum(valid.astype("i4"))
    margin = binary_erosion(valid) & (count >= 36)
    layers = []
    for arm in (*values, *split_values[0], *split_values[1]):
        image = np.full(size, np.nan, np.float32)
        image[rc] = arm
        layers.append(score_grid(image, valid, margin, count))
    core = margin & np.logical_and.reduce([np.isfinite(a) for a in layers])
    if not core.any():
        raise ValueError("No jointly scoreable grid in this scope")
    observed = np.stack([x[core] for x in layers[9:]]).reshape(2, len(VELOCITIES), -1)
    added, selector = paired_scores(observed)
    maps = list(layers[:9])
    for a in added:
        image = np.full(size, -np.inf)
        image[core] = a
        maps.append(image)
    xy = np.full((*size, 2), np.nan)
    xy[rc] = locations
    within = np.full(size, np.nan)
    within[rc] = aliased
    ranking = {key: alerts(np.where(core, score, -np.inf), core, xy)
               for key, score in zip(ARMS, maps, strict=True)}
    info = dict(nominal_cells=int(water_coords.sum()), physical_cells=int(valid.sum()),
                jointly_scoreable_cells=int(core.sum()), sampled_area_km2=float(core.sum()*GRID**2/1e6),
                n256_opposite_separation_lt_1_bin=int((within[core]<1.).sum()),
                split_selector=selector, candidates={k:len(a) for k,a in ranking.items()},
                field_candidates_z4={k:int((a[:, 0]>=4.).sum()) for k,a in ranking.items()})
    return dict(joint_xy=xy[core], alias_bins=within[core], **ranking), info


def search(research, scratch, ocean):
    sys.path[:0] = [str(research / "tools_local"), str(research / "denmark_rd_blind_search"),
                    str(PUB / "public_motion_rd_transfer")]
    from pyproj import Geod, Transformer
    from measure import alerts, geometry, spectrum_at, view_readout
    from sample import C, calculate, metadata, read_window
    from search import ring_sum, score_grid

    expected, = [e for e in json.loads(CLOCK.read_bytes()) if e["product_id"] == PRODUCT]
    assert expected["product_id"] == PRODUCT
    nested = read_module("nested_public_detector", PUB / "north_sea_nested_rd/run_nested.py")
    assert nested.PULSES == WIDTHS
    receipt_path = scratch / "lock.json"
    assert not receipt_path.exists()
    scratch.mkdir(exist_ok=False)
    footprint, stac_bytes = source_footprint(expected)
    nominal_area = abs(Geod(ellps="WGS84").geometry_area_perimeter(footprint)[0])/1e6
    np.testing.assert_allclose(nominal_area, expected["common_area_km2"], rtol=0, atol=1e-7)
    geo_ocean = json.loads(ocean.read_bytes())["features"]
    extent = box(*footprint.bounds)
    coastline = unary_union([shapely.make_valid(p).intersection(extent) for f in geo_ocean
                             if (p:=shape(f["geometry"])).intersects(extent)])
    sea = footprint.intersection(coastline)

    payload = ParallelPhase(expected["cphd"], LIMIT)
    try:
        info = metadata(payload)
        _, xml, _, sign, code = info
        assert code == "CI4" and xml.findtext("Global/DomainType") == "FX"
        grid, _, plane = geometry(xml)
        wgs = Transformer.from_crs(4978, 4326, always_xy=True)
        utm = Transformer.from_crs(4978, 32617, always_xy=True)
        lon, lat, _ = wgs.transform(*np.moveaxis(grid, -1, 0))
        active = plane & shapely.intersects_xy(footprint, lon, lat)
        water = shapely.intersects_xy(sea, lon[active], lat[active])
        if not active.any():
            raise ValueError('No nominal common geometry; waveform transfer has not started')
        points = grid[active]
        xy = np.column_stack(utm.transform(*points.T)[:2])
        del grid, lon, lat, plane
        raw, pvp, first = read_window(payload, info, rank_fraction=.5, pulse_count=256)
        assert raw.shape == (256, expected["cphd_dimensions"]["frequency_samples"])
        print("Fixed acquisition read", payload.total_read, flush=True)
        native = {n: nested.middle_window(n, len(raw)) for n in WIDTHS}
        halves = (slice(0, 128), slice(128, 256))
        spectra, part_spectra = {}, []
        def transformed(interval):
            params = {k: v[interval] for k, v in pvp.items()}
            spec = calculate(sign, raw[interval], params)
            del spec["range_compressed"]
            return spec, params
        for n, interval in native.items():
            spectra[n], _ = transformed(interval)
        for interval in halves:
            part_spectra.append(transformed(interval))
        del raw
        base = nested.sample(points, pvp, spectra, sign, C, spectrum_at)
        subs = [split_queries(points, result, params, sign, C, spectrum_at) for result, params in part_spectra]
        check = np.linspace(0, len(points)-1, 113, dtype=int)
        static = np.zeros((1, 3))
        for j, n in enumerate(WIDTHS):
            params = {k:v[native[n]] for k,v in pvp.items()}
            z = view_readout(points[check], static, params["TxTime"].mean(), params, spectra[n], sign)[0]
            np.testing.assert_allclose(base[j*3, check], z, equal_nan=True, rtol=2e-6, atol=1e-8)
        for a, (spectrum, params) in zip(subs, part_spectra, strict=True):
            z = view_readout(points[check], static, params["TxTime"].mean(), params, spectrum, sign)[0]
            np.testing.assert_allclose(a[0, check], z, equal_nan=True, rtol=2e-6, atol=1e-8)
        frequency, _ = query_geometry(points, pvp, spectra[256]["centered_carrier_hz"], sign, C)
        step = float(np.diff(spectra[256]["doppler_hz"]).mean())
        prf = len(spectra[256]["doppler_hz"]) * step
        alias_bins = np.abs((2.*frequency + prf/2.) % prf - prf/2.)/step
        all_banks, measured = {}, {}
        regions = (np.ones(len(water), dtype=bool), water)
        for scope, region in zip(DOMAINS, regions, strict=True):
            if not region.any():
                measured[scope] = dict(nominal_cells=0, jointly_scoreable_cells=0, sampled_area_km2=0.,
                                       skipped_reason="Original Charleston ocean mask does not intersect the common footprint")
                continue
            bank, receipt = rank_domain(base, subs, active, region, xy, alias_bins, ring_sum, score_grid, alerts)
            all_banks.update({scope+"_"+name:value for name,value in bank.items()})
            measured[scope] = receipt
        path = scratch / "rank_bank.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **all_banks)
        epoch = np.datetime64(xml.findtext("Global/Timeline/CollectionStart").removesuffix("Z"), "ns")
        delta = expected["tx"]["offset_fitted_only_at_center_seconds"]
        utc = epoch + np.timedelta64(round((pvp["TxTime"].mean()+delta)*1e9), "ns")
        write(receipt_path, dict(source=expected["cphd"], product=expected["product_id"],
                                 stac_bytes=stac_bytes, cphd_bytes=payload.total_read, cphd_cap_bytes=LIMIT,
                                 etag=payload.etag, footprint_km2=nominal_area,
                                 transport_reserved_bytes=payload.reserved, parallel_range_bytes=payload.chunk_size,
                                 transport_source_sha256=fingerprint(HERE / "parallel_ranges.py"),
                                 native_first_index=first, actual_vectors=len(pvp["TxTime"]),
                                 orbit_corrected_nested_center_utc=str(utc)+"Z",
                                 orbital_clock_receipt_sha256=fingerprint(CLOCK),
                                 protocol_sha256=fingerprint(PROTOCOL), bank_sha256=fingerprint(path),
                                 fixed_protocol_sha256=fingerprint(HERE / "FIXED_PROTOCOL_ZH.md"),
                                 search_source_sha256=fingerprint(Path(__file__)), ocean_cache_sha256=fingerprint(ocean),
                                 frequency_spacing_hz={str(n):float(np.diff(spectra[n]["doppler_hz"]).mean()) for n in WIDTHS},
                                 independently_checked_grid_queries=5*len(check), domains=measured,
                                 actual_reference_read_before_lock=False))
        print("Fixed rankings", {key: value["jointly_scoreable_cells"] for key,value in measured.items()}, flush=True)
    finally:
        payload.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("research", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("ocean", type=Path)
    a = p.parse_args()
    search(a.research, a.scratch, a.ocean)



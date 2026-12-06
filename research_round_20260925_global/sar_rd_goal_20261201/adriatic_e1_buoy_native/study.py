"""Compare one dated civilian buoy with matched ground and Doppler controls."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from urllib.parse import urlsplit
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod
import shapely
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "adriatic_static_geometry"
COASTAL = HERE.parent / "independent_public_coastal_pairs"
sys.path[:0] = [str(STATIC), str(COASTAL)]
import measure as m

ANCHOR = (12.5701, 44.14325)
OFFSET_M = 600.
ARMS = ("signed", "opposite", "frequency_mean", "focused")
RAW_LIMIT = 12_000_000
GRD_LIMIT = 12_000_000
PUBLIC_RESOLVE = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def geometries():
    geod = Geod(ellps="WGS84")
    return [Point(ANCHOR)] + [
        Point(geod.fwd(*ANCHOR, azimuth, OFFSET_M)[:2])
        for azimuth in (90., 0., 270., 180.)
    ]


def site_grids(points, grids, domain, footprint):
    sites = []
    for pt in points:
        if not (domain.covers(pt) and footprint.covers(pt)):
            raise ValueError("Matched offset outside one common wet footprint")
        eligible = [(g, rc) for g in grids if (rc := g.center(pt)) is not None]
        g, rc = max(eligible, key=lambda x: x[0].margin(x[1]))
        ov, llh, xyz = g.window(rc)
        water = (shapely.intersects_xy(domain, llh[..., 0], llh[..., 1])
                 & shapely.intersects_xy(footprint, llh[..., 0], llh[..., 1]))
        if not water[7, 7] or np.sum(water & m.RING) < 12:
            raise ValueError("Matched offset has insufficient wet support")
        sites.append(dict(grid=g, overview=ov, llh=llh, xyz=xyz, water=water))
    return sites


def compare(work, trial):
    _, _, pairs, domains, _ = m.load_scopes()
    points = geometries()
    h, ann, _ = next(p for p in pairs if p[1][6].covers(points[0]))
    if sum(p[1][6].covers(points[0]) for p in pairs) != 1 or h["i"] != 17 or h["swath"] != "IW2":
        raise ValueError("Expected one previously admitted IW2 footprint")
    orig_data = m.PRIVATE
    metadata = json.loads((STATIC / "metadata.json").read_bytes())
    grids = [m.Grid(meta) for meta in metadata]
    sites = site_grids(points, grids, domains["burst_water"], ann[6])
    orbit = m.orbit()
    instrument, = {s["grid"].entry["aux_instrument"] for s in sites}
    aux = ET.parse(orig_data / (instrument + "_instrument.xml"))
    for g in grids:
        g.folder = work / g.entry["product"]
        g.folder.mkdir(exist_ok=True)
    m.PRIVATE = work
    get = m.get
    requests = {}
    transferred = Counter()

    def verified_read(url, path, br=None, size=None):
        is_echo = url.startswith(PUBLIC_RESOLVE) and "/echo/c/" in urlsplit(url).path
        is_grd_tile = "?adriatic_tile=" in url
        kind = "echo" if is_echo else "grd_tile" if is_grd_tile else "metadata"
        if is_echo or is_grd_tile:
            if not (trial / "lock.json").is_file():
                raise ValueError("Signal read before geometry freeze")
            limit = RAW_LIMIT if is_echo else GRD_LIMIT
            if size is None or not 0 < size <= limit - transferred[kind]:
                raise ValueError(f"Bounded {kind} content exceeded")
        buf = get(url, path, br, size)
        transferred[kind] += len(buf)
        requests[url] = dict(kind=kind, bytes=len(buf), sha256=sha256(buf).hexdigest())
        return buf

    m.get = verified_read
    try:
        plan = m.echo_plan(h, sites, orbit, aux)
        if len(plan["sites"]) != len(points):
            raise ValueError("At least one offset lacks matched range support")
        size = sum(plan["sizes"][i] for i in plan["files"])
        if not 0 < size <= RAW_LIMIT:
            raise ValueError("Bounded echo plan exceeded")
        if any(not np.all(np.isfinite(col)) or not np.all(np.isfinite(f))
               for _, col, f, _ in plan["sites"]):
            raise ValueError("Non-finite physical coordinates")
        dep = STATIC.parent / "adriatic_vessel_reference" / "results.json"
        write(trial / "lock.json", dict(
            protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
            reference_sha256=digest(dep),
            focused_scene_count=len({s["grid"].entry["product"] for s in sites}),
            mother_product=m.PRODUCT, native_burst=h["i"], swath=h["swath"], native_shape=h["shape"],
            compression_chunk_shape=h["ch"], common_window_pulses=m.N,
            chunk_row=plan["row"], aperture_s=plan["elapsed_s"],
            abs_geometry_steering_difference_median_hz=plan["discrepancy"],
            planned_echo_byte_count=size, planned_range_block_count=len(plan["files"]),
            matched_reference_count=len(sites),
            ground_coordinate_sha256=sha256(np.asarray([s["llh"] for s in sites],
                                                        dtype="<f8").tobytes()).hexdigest(),
            model_coordinate_sha256=sha256(np.asarray([(col, f) for _, col, f, _ in plan["sites"]],
                                                       dtype="<f8").tobytes()).hexdigest(),
            wet_ring_count=[int(np.sum(s["water"] & m.RING)) for s in sites],
            pre_signal_sources={key: val for key, val in requests.items()}))
        print(f"Locked one matched IW2 aperture and {len(plan['files'])} echo blocks.", flush=True)
        rows, qa = m.measure(plan)
        if len(rows) != len(points):
            raise ValueError("Incomplete matched common support after measurement")
        if transferred["echo"] != size:
            raise ValueError("Measured echo bytes differ from locked count")
        measured = {}
        for arm in ARMS:
            v = np.asarray([r[arm] for r in rows])
            measured[arm] = {}
            for i, label in enumerate(("center", "central_3x3_peak")):
                diffs = v[0, i] - v[1:, i]
                measured[arm][label] = dict(anchor_db=float(v[0, i]),
                    displaced_range_db=[float(v[1:, i].min()), float(v[1:, i].max())],
                    anchor_minus_displaced_median_db=float(v[0, i] - np.median(v[1:, i])),
                    anchor_exceeds_displaced=int((diffs > 0).sum()))
        write(trial / "results.json", dict(
            lock_sha256=digest(trial / "lock.json"), measured=measured,
            anchor_signed_minus_opposite_db=[float(a - b) for a,b in zip(rows[0]["signed"], rows[0]["opposite"])],
            same_support_control_count=4,
            transferred_bytes=transferred, source_receipts=requests,
            independent_direct_range_and_parseval_max=np.max(qa, axis=0).tolist(),
            per_alarm_source_attribution=None, formal_confirmation_scored=False))
    finally:
        m.PRIVATE = orig_data
        m.get = get


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Inconsistent prior result state")
    with TemporaryDirectory(prefix="e1_buoy_", dir=m.PRIVATE.parent.parent) as temporary:
        work = Path(temporary)
        compare(work, work)
        if args.verify:
            for name in names:
                if (HERE / name).read_bytes() != (work / name).read_bytes():
                    raise ValueError(f"Independent replay changed {name}")
            write(HERE / "verification.json", dict(
                byte_exact={name: digest(work / name) for name in names},
                no_formal_confirmation_scored=True))
        else:
            for name in names:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()

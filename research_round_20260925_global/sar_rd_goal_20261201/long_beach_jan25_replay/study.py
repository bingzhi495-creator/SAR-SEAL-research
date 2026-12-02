"""Replay the pre-registered public January 25 Long Beach short aperture and score AIS."""

import argparse
from argparse import Namespace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Geod, Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import shapely
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "long_beach_clock_check"), str(PUBLIC / "phase_history_rd"),
                str(PUBLIC / "public_phase_catalogue_followup"), str(PUBLIC / "public_xband_phase_history")]
import admit
import catalogue
import gec_transport
import plane
import range_transport
import water

BASE = (
    "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/"
    "Port%20of%20Long%20Beach%2C%20California%2C%20United%20States/"
    "9861a233-2ace-49db-8a46-03657a82ff68/2025-01-25-18-40-13_UMBRA-10/"
    "2025-01-25-18-40-13_UMBRA-10"
)
AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-25.csv.zst"
AIS_SIZE = 200659255
COUNTIES = ("06037", "06059")
RADII = (20, 50, 120)
EPSG = 32611
SPACING = 24.
GEOD = Geod(ellps="WGS84")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf8")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def date_boundaries(plane_summary, product):
    dates = tuple(datetime.fromisoformat(t).timestamp() for t in plane_summary["first_mid_last_transmit_utc"])
    start = datetime.fromisoformat(product["start_utc"].replace("Z", "+00:00")).timestamp()
    whole = tuple(start + s for s in product["tx_first_last_s"])
    assert whole[0] <= dates[0] < dates[1] < dates[2] <= whole[1]
    return dates, whole


def lock(cache, water_cache):
    cache.mkdir(parents=True, exist_ok=True)
    intake = cache / "intake"
    intake.mkdir(exist_ok=True)
    catalogue.CACHE = intake
    stac = json.loads(admit.get(BASE+".stac.v2.json", intake/"item.json")[0])
    radar = catalogue.pair(BASE, stac)
    radar.pop("geometry_check", None)
    assert radar["equal_core_name_and_start"] and radar["native_shape"] == [61355, 64152]
    assert radar["polarization"] == "V:V"
    write(HERE/"source.json", radar)

    range_transport.CACHE = cache / "bounded_cphd"
    plane.PublicFile = range_transport.BoundedPhaseFile
    gec_transport.DATA = cache
    derived = cache / "plane_cache.npz"
    with gec_transport.local_gec(radar["GEC"]) as official:
        plane.main(Namespace(url=radar["CPHD"], gec=official, out=HERE/"plane.json",
                             spacing=SPACING, cache=derived))
    geom = read(HERE/"plane.json")
    date_boundaries(geom, radar)
    assert geom["input_pulses"] == 64 and geom["historical_positions_used"] is False
    water.lock(Namespace(plane=derived, out=HERE/"blind.json", output_dir=cache, water_cache=water_cache,
                         counties=COUNTIES, epsg=EPSG))
    blind = read(HERE/"blind.json")
    assert blind["positions_sha256"] == digest(cache/"water_blind.npz") and blind["frozen_no_labels"]
    write(HERE/"lock.json", dict(plane_sha256=digest(HERE/"plane.json"), blind_sha256=digest(HERE/"blind.json"),
                                source_sha256=digest(HERE/"source.json"), frozen_before_official_AIS=True,
                                formal_confirmation_scored=False))


def import_scorer():
    # Avoid another case's local measure module when loading its two pure association functions.
    from importlib.util import module_from_spec, spec_from_file_location
    sys.path.insert(0, str(PUBLIC/"long_beach_first_blind"))
    spec = spec_from_file_location("prior_association", PUBLIC/"long_beach_first_blind"/"score.py")
    module = module_from_spec(spec)
    saved = sys.modules.pop("measure", None)
    try:
        spec.loader.exec_module(module)
    finally:
        if saved is not None:
            sys.modules["measure"] = saved
    return module


def geometry(cache, water_cache, module, radar, blind):
    association = module.association
    association.HERE, association.DATA = HERE, cache
    key = 11
    association.LOCKS = {key: ("", "blind.json", blind["positions_sha256"])}
    with np.load(cache/"plane_cache.npz", allow_pickle=False) as z:
        axes = z["xyz"], z["basis"], float(z["spacing"])
    _, searched, fields, _, summary = association.mesh(key, EPSG, axes)
    corner_file = cache/"intake"/"newark"/"common_geometry.geojson"
    common = shapely.from_geojson(corner_file.read_text(encoding="utf-8"))
    expected = radar["area_km2"]["intersection"]
    assert abs(abs(GEOD.geometry_area_perimeter(common)[0])/1e6 - expected) < .0001
    polygon, _ = water.water_mask(water_cache, COUNTIES)
    to_utm = Transformer.from_crs(4326, EPSG, always_xy=True).transform
    to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True).transform
    chart = transform(Transformer.from_crs(4269, EPSG, always_xy=True).transform,
                      shapely.segmentize(polygon.intersection(common.buffer(.01)), .0001))
    overlap = chart.intersection(transform(to_utm, shapely.segmentize(common, .0001)))
    clipped = transform(to_ll, searched.intersection(overlap))
    area = sum(abs(GEOD.geometry_area_perimeter(orient(part, sign=1))[0])/1e6
               for part in shapely.get_parts(clipped) if part.geom_type == "Polygon")
    summary.update(searched_water_and_common_km2=area, area_budget_for_benchmark_extras=int(area//1000),
                   alerts_outside_exact_water_and_common={
                       name: int((~shapely.intersects_xy(overlap, *points.T)).sum())
                       for name, points in fields.items()})
    return common, chart, searched, fields, summary


def compare(module, ll, points):
    d = np.empty((len(ll), len(points)))
    for i, p in enumerate(ll):
        if len(points):
            d[i] = GEOD.inv(np.full(len(points), p[0]), np.full(len(points), p[1]), *points.T)[-1]
    out = {}
    for radius in RADII:
        hit = module.association.counts(d, radius)
        if d.shape[0] and d.shape[1]:
            n = int((maximum_bipartite_matching(csr_matrix(d <= radius), perm_type="column") >= 0).sum())
            assert hit["matched"] == n, (hit, n)
        out[str(radius)] = hit
    return out


def score(cache, water_cache):
    locked = read(HERE/"lock.json")
    for name in ("plane", "blind", "source"):
        assert digest(HERE/(name+".json")) == locked[name+"_sha256"]
    blind = read(HERE/"blind.json")
    assert digest(cache/"water_blind.npz") == blind["positions_sha256"]
    radar = read(HERE/"source.json")
    clocks, whole = date_boundaries(read(HERE/"plane.json"), radar)
    legacy = import_scorer()
    import stream_ais

    common, water_area, searched, fields, domain = geometry(cache, water_cache, legacy, radar, blind)
    stream_ais.URL, stream_ais.SIZE, stream_ais.DAY = AIS, AIS_SIZE, "2025-01-25"
    rows, receipt = stream_ais.read(clocks[1], common.bounds)
    reference_groups, reference_summary = legacy.references(rows, clocks, whole)
    alerts = {name: legacy.association.project(points, EPSG, 4326) if len(points) else points
              for name, points in fields.items()}
    reference, results = {}, {}
    for group, candidates in reference_groups.items():
        ll = np.asarray([p for p in candidates if common.covers(Point(p))]).reshape(-1, 2)
        xy = legacy.association.project(ll, 4326, EPSG) if len(ll) else ll
        wet = shapely.intersects_xy(water_area, *xy.T)
        eligible = wet & shapely.intersects_xy(searched, *xy.T)
        reference[group] = dict(common_nominal=len(ll), mapped_water=int(wet.sum()), scored=int(eligible.sum()))
        results[group] = {arm: compare(legacy, ll[eligible], values) for arm, values in alerts.items()}
    write(HERE/"archive.json", receipt)
    write(HERE/"results.json", dict(lock_sha256=digest(HERE/"lock.json"), references=reference, domain=domain,
                                   matches=results, advisory_local_reference_screen=reference_summary,
                                   full_precision_or_true_false_alarm_density_available=False,
                                   formal_confirmation_scored=False))
    print("Study and archive receipts written.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("lock", "score"))
    p.add_argument("cache", type=Path)
    p.add_argument("water_cache", type=Path)
    a = p.parse_args()
    (lock if a.stage=="lock" else score)(a.cache, a.water_cache)


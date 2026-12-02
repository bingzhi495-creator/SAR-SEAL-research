"""Link admitted early references to public independent offshore catalogues."""
import argparse
from collections import Counter
from hashlib import md5
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import requests
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / "early_native_candidate_pool"
sys.path[:0] = [str(PREVIOUS), str(ROOT / "west_catalogue_asof")]
import build
from overlap import read_catalogue, EXPECTED

WIND_URL = "https://zenodo.org/records/18735421/files/DeepOWT_locations_quarterly_labels.parquet?download=1"
WIND_MD5 = "71d141c9849f15ab5fe77e1649dea406"
RADII = (50, 100, 200, 400)
OIL_REFERENCE = "https://zenodo.org/records/18350974"
WIND_REFERENCE = "https://zenodo.org/records/18735421"


def load_references(data, project):
    from shapely.prepared import prep

    base, _, _, _ = build.scan.setup(project)
    from score_ground import reference_by_product
    from affine import Affine

    report = {}
    for day in build.DATES:
        geom, _ = build.folders(project, day)
        product = build.scan.read(geom / "private/selection.json")["product"]
        _, _, water, _, grid, _, _, inverse = build.location(project, day, base)
        with np.load(data / PREVIOUS.name / f"{day}_train.npz", allow_pickle=False) as bank:
            calls, ships = bank["calls"], bank["is_ship"]
        rows, cols = calls[:, 1:].astype(int).T
        lon, lat = inverse.transform(*((grid * Affine.scale(2)) * (cols + .5, rows + .5)))
        known = reference_by_product(geom / "private/source.csv", {product: prep(water)})[product]
        labels = np.asarray([kind for kind, _ in known])
        centres = np.stack([point for _, point in known])
        candidate_xyz = build.xyz(lon, lat)
        links = cKDTree(centres).query_ball_point(candidate_xyz, 200.)
        assert all(len(link) == 1 for link in links)
        ids = [link[0] for link in links]
        assert len(set(ids)) == len(ids)
        np.testing.assert_array_equal(np.where(ships, "ship", "nonship"), labels[ids])
        report[day] = (centres[ids], candidate_xyz, ships)
    assert sum(len(v[2]) for v in report.values()) == 214
    return report


def oil_history(rows, day):
    year, month = int(day[:4]), int(day[:6])
    both_years, labelled_year, by_month = [], [], []
    for _, _, annual, install, removal in rows:
        years = {int(yr) for yr in re.findall(r"\b\d{4}\b", annual or "")}
        installed = int(install) if install else None
        removed = int(removal) if removal else None
        no_conflict = (installed is None or installed < month) and (removed is None or removed > month)
        labelled_year.append(year in years)
        both_years.append({year - 1, year} <= years and no_conflict)
        by_month.append({year - 1, year} <= years and installed is not None and no_conflict)
    return dict(catalogue_all=np.ones(len(rows), dtype=bool),
                date_year_detected=np.asarray(labelled_year),
                previous_and_same_year_without_known_month_conflict=np.asarray(both_years),
                known_installation_month_before_acquisition_with_annual_support=np.asarray(by_month))


def oil(data):
    rows = read_catalogue(data)
    lon, lat = np.asarray([record[:2] for record in rows]).T
    return build.xyz(lon, lat), {day: oil_history(rows, day) for day in build.DATES}


def source_url(url, fingerprint):
    response = requests.get(url, timeout=(15, 40))
    response.raise_for_status()
    content = response.content
    assert md5(content).hexdigest() == fingerprint
    return content


def quarter_field(year, quarter):
    stamp = year * 4 + quarter - 1
    return f"Y{stamp // 4}Q{stamp % 4 + 1}"


def wind():
    import pyarrow.parquet as parquet
    import shapely

    payload = source_url(WIND_URL, WIND_MD5)
    table = parquet.read_table(io.BytesIO(payload))
    geo = json.loads(table.schema.metadata[b"geo"])
    assert geo["primary_column"] == "geometry"
    points = shapely.from_wkb(table["geometry"].to_pylist())
    lon, lat = shapely.get_x(points), shapely.get_y(points)
    assert len(points) == 15606 and np.isfinite(lon).all() and np.isfinite(lat).all()
    assert (np.abs(lon) <= 180.).all() and (np.abs(lat) <= 90.).all()
    assert len(set(table["unit_id"].to_pylist())) == len(points)
    mature = ["offshore wind turbine", "offshore wind farm substation"]
    output = {}
    for day in build.DATES:
        q = (int(day[4:6]) - 1) // 3 + 1
        year = int(day[:4])
        current = np.array(table[quarter_field(year, q)].to_pylist())
        prior = np.array(table[quarter_field(year, q - 1)].to_pylist())
        current_mature = np.isin(current, mature)
        stable = current_mature & (current == prior)
        output[day] = dict(
            catalogue_all=np.ones(len(points), dtype=bool),
            built_in_current_quarter=current_mature,
            same_built_type_preceding_and_current_quarter=stable,
            turbine_preceding_and_current_quarter=stable & (current == mature[0]),
            substation_preceding_and_current_quarter=stable & (current == mature[1]),
        )
    return build.xyz(lon, lat), output


def vicinity(points, ships, tree):
    distance, idx = tree.query(points, k=1)
    return dict(
        ships={str(r): int((ships & (distance <= r)).sum()) for r in RADII},
        explicit_nonships={str(r): int((~ships & (distance <= r)).sum()) for r in RADII},
        explicit_nonships_linked_to_distinct_centres={str(r): int(np.unique(idx[~ships & (distance <= r)]).size)
                                                      for r in RADII},
    )


def compare(xyz, temporal, references):
    output = {}
    for day, (known, candidates, ships) in references.items():
        record = dict(ships=int(ships.sum()), explicit_nonships=int((~ships).sum()), temporal_filter={})
        for label, mask in temporal[day].items():
            points = np.unique(xyz[mask], axis=0)
            tree = cKDTree(points)
            record["temporal_filter"][label] = dict(eligible_unique_centres=len(points),
                                                   reference_distances=vicinity(known, ships, tree),
                                                   detector_candidate_distances=vicinity(candidates, ships, tree))
        output[day] = record
    return output


def audit(data, project, selection=("oil_gas", "wind")):
    refs = load_references(data, project)
    report = dict(
        provenance={},
        matching=dict(
            radii_m=RADII,
            reference_identity_max_distance_m=200,
            read_coordinates_only_from_ordinary_early_development=True,
            independently_authored_infrastructure_catalogue=True,
            independent_sensor_verification=False,
            subtype_truth_or_clutter_identity_confirmed=False,
        ),
        formal_confirmation_scored=False,
    )
    loaders = {
        "oil_gas": (lambda: oil(data), OIL_REFERENCE, "2026-01-23", EXPECTED),
        "wind": (wind, WIND_REFERENCE, "2026-02-22", WIND_MD5),
    }
    for name in selection:
        read, source, release, expected = loaders[name]
        xyz, by_day = read()
        report["provenance"][name + "_catalogue"] = dict(
            source=source, release=release, archive_md5=expected, source_rows=len(xyz))
        report[name] = compare(xyz, by_day, refs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "catalogue_linkage.json")
    parser.add_argument("--catalogue", nargs="+", choices=("oil_gas", "wind"),
                        default=("oil_gas", "wind"))
    args = parser.parse_args()
    report = audit(args.data.resolve(), args.project.resolve(), args.catalogue)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    for name in args.catalogue:
        print(name, {day: {mode: rows["reference_distances"]["explicit_nonships"]["200"]
                           for mode, rows in record["temporal_filter"].items()}
                     for day, record in report[name].items()}, flush=True)

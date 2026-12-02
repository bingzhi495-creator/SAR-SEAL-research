"""Audit current-pass support against bounded public STAC footprints, without labels."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import json
import sys
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
FORMER = HERE.parent / "west_grd_novelty"
sys.path.insert(0, str(FORMER))
from measure import ORIGINAL_HIGH, sampling_offsets
from source_candidates import audit, candidates
from early_reference import inverse_utm, utm
from raster import GRD

DAYS = ("20200824", "20200910")
API = "https://earth-search.aws.element84.com/v1/search"
API_HOST = "earth-search.aws.element84.com"
COLLECTION = "sentinel-1-grd"
LIMIT = 100
CAP = 1024 * 1024
MARGIN_M = 360.
DATE_MARGIN_MINUTES = 6


def load(path):
    return json.loads(audit.ordinary(path).read_text(encoding="utf-8-sig"))


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def clamped_query(archive, xy, zone):
    begin = stamp(archive["start"]) - timedelta(minutes=DATE_MARGIN_MINUTES)
    end = stamp(archive["end"]) + timedelta(minutes=DATE_MARGIN_MINUTES)
    lo, hi = xy.min(axis=0) - MARGIN_M, xy.max(axis=0) + MARGIN_M
    en = np.array([lo, [lo[0], hi[1]], hi, [hi[0], lo[1]]])
    bounds = inverse_utm(en, zone)[:, ::-1]
    bbox = [*bounds.min(axis=0), *bounds.max(axis=0)]
    def iso(t):
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")
    params = {"collections": COLLECTION, "limit": LIMIT, "bbox": ",".join(map(str, bbox)),
              "datetime": iso(begin) + "/" + iso(end)}
    url = API + "?" + urlencode(params)
    population = []
    seen = set()
    total_bytes = 0
    expected = None
    pages = 0
    while url:
        if pages >= 3:
            raise ValueError("The bounded catalogue search did not finish in three pages")
        remaining = CAP - total_bytes
        target = urlsplit(url)
        if target.netloc != API_HOST or target.scheme != "https" or target.path != "/v1/search":
            raise ValueError("Unexpected Earth Search page destination")
        with urlopen(Request(url, headers={"Accept": "application/geo+json"}), timeout=25) as response:
            returned = urlsplit(response.geturl())
            if returned.netloc != API_HOST or returned.scheme != "https" or response.status != 200:
                raise ValueError("Unexpected Earth Search response")
            size = response.headers.get("Content-Length")
            if size and int(size) > remaining:
                raise ValueError("STAC response exceeded the bounded manifest size")
            raw = response.read(remaining + 1)
        total_bytes += len(raw)
        if total_bytes > CAP:
            raise ValueError("STAC response exceeded the bounded manifest size")
        pages += 1
        record = json.loads(raw)
        features = record["features"]
        if pages == 1:
            expected = record.get("numberMatched", record.get("context", {}).get("matched"))
        if len(features) > LIMIT or any(feat["id"] in seen for feat in features):
            raise ValueError("Unexpected duplicate or excessive STAC response")
        seen.update(feat["id"] for feat in features)
        population.extend(features)
        previous = url
        url = None
        if features:
            for link in record["links"]:
                if link["rel"] == "next" and link.get("method", "GET") == "GET":
                    url = link["href"]
                    if previous == url:
                        raise ValueError("STAC pagination did not advance")
                    break
    if expected is not None and int(expected) != len(population):
        raise ValueError("Public GRD search results were truncated")
    return population, total_bytes, expected, pages


def identity(feature, current):
    props = feature["properties"]
    asset = feature.get("assets", {}).get("vh", {}).get("href")
    if not asset or feature.get("collection") != COLLECTION:
        return None
    requested = ("sat:absolute_orbit", "sat:relative_orbit", "sat:orbit_state", "platform")
    expected = (current["absolute_orbit"], current["relative_orbit"], current["orientation"], current["platform"])
    if tuple(props.get(k) for k in requested) != expected or props.get("sar:instrument_mode") != "IW":
        return None
    path = urlsplit(asset)
    parts = path.path.split("/")
    if path.scheme != "s3" or path.netloc != "sentinel-s1-l1c" or len(parts) < 4:
        raise ValueError("Unexpected public GRD asset path")
    product = parts[-3]
    if not product.startswith(("S1A_IW_GRDH_", "S1B_IW_GRDH_")) or parts[-2:] != ["measurement", "iw-vh.tiff"]:
        return None
    return product


def projection(geography, zone):
    nominal = shape(geography)
    if not nominal.is_valid or nominal.is_empty or nominal.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("Invalid catalogue footprint")
    def xy(lon, lat):
        return tuple(np.moveaxis(utm(np.asarray(lon), np.asarray(lat), zone), -1, 0))
    return transform(xy, shapely.segmentize(nominal, max_segment_length=.02))


def selections(data, project, day, scope):
    calls, zone, origin = candidates(data, project, day, scope)
    root = data / HERE.name / f"{day}_current.npz"
    with np.load(audit.ordinary(root), allow_pickle=False) as values:
        np.testing.assert_array_equal(calls, values[f"{scope}_calls"])
        hi = calls[:, 0] >= ORIGINAL_HIGH
        ready = values[f"{scope}_ready"][hi]
        disk = values[f"{scope}_disk_fraction"][hi]
        ring = values[f"{scope}_ring_fraction"][hi]
    xy = origin + 20. * np.column_stack((calls[hi, 2] + .5, -calls[hi, 1] - .5))
    return xy, zone, ready, disk, ring


def support(footprint, xy):
    offsets = sampling_offsets()
    radius = np.linalg.norm(offsets, axis=1)
    inner = radius <= 160.
    center, = np.flatnonzero(radius == 0.)
    geometric_points = shapely.points(xy)
    boundary = shapely.distance(geometric_points, footprint.boundary)
    inside = shapely.covers(footprint, geometric_points)
    obs = shapely.covers(footprint, shapely.points(xy[:, None] + offsets[None, :]))
    np.testing.assert_array_equal(obs[:, center], inside)
    return {"center": inside, "entire_360m_disk": inside & (boundary >= 360.),
            "any_of_360m_disk": shapely.distance(geometric_points, footprint) <= 360.,
            "sampled_90pct_gate": inside & (obs[:, inner].mean(axis=1) >= .90)
                                  & (obs[:, ~inner].mean(axis=1) >= .90)}


def counts(flags, keep):
    return {key: int((v & keep).sum()) for key, v in flags.items()}


def native_partition(reader, xy, zone, ready, observed_disk, observed_ring):
    offset = sampling_offsets()
    radius = np.linalg.norm(offset, axis=1)
    inner, center = radius <= 160., radius == 0.
    positions = (xy[:, None] + offset).reshape(-1, 2)
    px = reader.geometry.pixel(inverse_utm(positions, zone))
    finite = np.isfinite(px).all(axis=1)
    r, c = np.rint(np.where(finite[:, None], px, -1.)).astype(int).T
    bounds = finite & (r >= 3) & (r < reader.height - 3) & (c >= 3) & (c < reader.width - 3)
    yy, xx = r % reader.tile_height, c % reader.tile_width
    tile = (yy >= 3) & (yy < reader.tile_height - 3) & (xx >= 3) & (xx < reader.tile_width - 3)
    one = (yy >= 1) & (yy < reader.tile_height - 1) & (xx >= 1) & (xx < reader.tile_width - 1)
    exact_image = bounds.reshape(len(xy), -1)
    with_tile = (bounds & tile).reshape(len(xy), -1)
    def gate(support):
        d = support[:, inner].mean(axis=1)
        g = support[:, ~inner].mean(axis=1)
        return support[:, center].ravel() & (d >= .9) & (g >= .9), d, g
    img, _, _ = gate(exact_image)
    same_tile, _, _ = gate((bounds & one).reshape(len(xy), -1))
    guarded, d, r = gate(with_tile)
    assert np.all(~guarded | same_tile) and np.all(~same_tile | img)
    assert np.all(d + 1e-7 >= observed_disk) and np.all(r + 1e-7 >= observed_ring)
    assert np.all(~ready | guarded)
    holes = ~ready
    return dict(native_image_support_rejected=int((holes & ~img).sum()),
                tile_guard_rejected_after_native_support=int((holes & img & ~guarded).sum()),
                geometry_passed_but_measured_rejected=int((holes & guarded).sum()),
                guard_1_eligible_additions=int((holes & same_tile & ~guarded).sum()),
                guard_0_additional_after_guard_1=int((holes & img & ~same_tile).sum()),
                exact_disk_and_ring_fraction_match=int((holes & np.isclose(d, observed_disk, atol=1e-7) &
                                                         np.isclose(r, observed_ring, atol=1e-7)).sum()))

def main(data, project, archive, output):
    results = {}
    for day in DAYS:
        current = load(archive / f"inventory_{day}.json")["current"]
        original, zone, ready, _, _ = selections(data, project, day, "full")
        metadata, size, matched, pages = clamped_query(current, original[~ready], zone)
        scenes = {}
        for feat in metadata:
            product = identity(feat, current)
            if product is not None:
                if product in scenes:
                    raise ValueError("Duplicated product in the STAC query")
                scenes[product] = projection(feat["geometry"], zone)
        id0 = current["product"]
        archived = projection(current["outline"], zone)
        if id0 in scenes and not archived.equals(scenes[id0]):
            raise ValueError("Archived and current STAC footprints differ for the selected product")
        neighbors = {key: value for key, value in sorted(scenes.items()) if key != id0}
        collective = unary_union([archived, *neighbors.values()])
        reader = GRD(id0, current["vh"], current["annotation"], zone, archive)
        rows = {}
        for scope in ("full", "sub"):
            xy, _, ready, disk, ring = selections(data, project, day, scope)
            current_counts = support(archived, xy)
            all_counts = support(collective, xy)
            absent = ~ready
            row = {"high_candidates": len(xy), "observed_ready": int(ready.sum()),
                   "observed_missing": int(absent.sum()),
                   "observed_missing_due_to_disk_below_90pct": int((absent & (disk < .90)).sum()),
                   "observed_missing_due_to_ring_below_90pct": int((absent & (ring < .90)).sum()),
                   "existing_ready_outside_nominal_center": int((ready & ~current_counts["center"]).sum()),
                   "selected_product_missing_coverage": counts(current_counts, absent),
                   "selected_and_neighbors_missing_coverage": counts(all_counts, absent),
                   "increment_by_catalogue_neighbors": {
                       k: int((all_counts[k] & ~current_counts[k] & absent).sum()) for k in all_counts},
                   "individually_by_neighbor": {key: counts(support(poly, xy), absent)
                                                for key, poly in neighbors.items()}}
            row["native_annotation_and_header_only"] = native_partition(reader, xy, zone, ready, disk, ring)
            rows[scope] = row
        assert reader.network_bytes == reader.local_tiles == 0
        results[day] = {"selected_product": id0, "selected_returned_by_STAC": id0 in scenes,
                        "query_metadata_bytes": size, "query_pages": pages, "query_catalogue_rows": len(metadata),
                        "catalogue_matched_count_when_provided": matched,
                        "same_orbit_neighbor_products": list(neighbors), "scopes": rows}
        print(day, rows["full"], flush=True)
    answer = {"metadata_endpoint": API, "collection": COLLECTION,
              "query_limit_features": LIMIT, "query_limit_response_bytes": CAP,
              "query_time_margin_minutes_per_side": DATE_MARGIN_MINUTES,
              "analysis_radius_m": MARGIN_M, "scores_used_to_select_rows_only": True,
              "reference_labels_used": False, "measurement_bytes_requested": 0, "cases": results}
    output.write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "footprint.json")
    args = cli.parse_args()
    main(args.data, args.project, args.archive, args.output)

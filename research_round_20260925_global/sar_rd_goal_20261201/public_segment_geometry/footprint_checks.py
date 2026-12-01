"""Compare public NASA and Copernicus focused-burst footprints and summarize raw pulse sampling."""
from collections import Counter
import json
from urllib.parse import urlencode

from shapely.geometry import Polygon, shape
from shapely.ops import transform, unary_union

from baseline import LOCAL, OUT, fetch, save
from catalog import CMR, TM


def area_km2(geometry):
    return transform(TM, geometry).area / 1e6


def main():
    query = dict(collection_concept_id="C2709161906-ASF", temporal="2024-04-03T05:24:29Z,2024-04-03T05:25:12Z",
                 page_size=200)
    entries = {r["id"]: r for r in fetch(CMR + "?" + urlencode(query))["feed"]["entry"]}
    features = json.loads((LOCAL / "matched_bursts.geojson").read_text())["features"]
    raw = json.loads((LOCAL / "instrument.json").read_text())
    polygons, overlaps = [], []
    groups = {}
    for feature, rec in zip(features, raw):
        prop = feature["properties"]
        assert prop["index"] == rec["index"]
        poly = shape(feature["geometry"])
        polygons.append(poly)
        entry = entries[prop["cmr_id"]]
        coordinates, = entry["polygons"][0]
        latlon = list(map(float, coordinates.split()))
        assert len(latlon) % 2 == 0
        nasa = Polygon(zip(latlon[1::2], latlon[0::2]))
        assert nasa.is_valid and poly.is_valid
        a, b = transform(TM, nasa), transform(TM, poly)
        overlaps.append(a.intersection(b).area / a.union(b).area)
        groups.setdefault(rec["swath"], Counter()).update([rec["echo_shape"][0]])
    assert len(polygons) == 36
    union = unary_union(polygons)
    interior = unary_union(polygons[1:-1])
    save(OUT / "footprint_checks.json", dict(
        independent_catalog_comparisons=len(overlaps), catalog_footprint_iou_range=[min(overlaps), max(overlaps)],
        catalog_footprint_iou_median=sorted(overlaps)[len(overlaps)//2],
        per_swath_pulses_per_group_histograms=groups,
        first_and_last_line_counts=[raw[0]["echo_shape"][0], raw[-1]["echo_shape"][0]],
        interior_bursts=len(polygons)-2, all_focused_footprints_union_km2=area_km2(union),
        interior_focused_footprints_union_km2=area_km2(interior),
        first_focused_footprint_km2=area_km2(polygons[0]), last_focused_footprint_km2=area_km2(polygons[-1]),
        scope="Footprints are catalog SLC polygons. The raw chip has no independently verified ground footprint or evaluable ocean area."))


if __name__ == "__main__":
    main()

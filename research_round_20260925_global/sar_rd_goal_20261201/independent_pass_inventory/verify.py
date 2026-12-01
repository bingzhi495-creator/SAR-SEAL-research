"""Cross-check polygon areas in two equal-area CRSs and published count conservation."""
from collections import Counter
import csv
import json

from shapely import segmentize
from shapely.ops import transform

from fetch_public import HERE, ZARR
from inventory import catalog, store, water_masks
from pyproj import Transformer


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    inventory = load("inventory.json")
    with (HERE / "inventory.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["official_echo_collection"] for r in rows}) == inventory["total"]
    assert Counter(r["status"] for r in rows) == inventory["status_counts"]
    assert Counter(r["footprint_catalog"] for r in rows) == inventory["catalog_counts"]
    candidate, = [r for r in rows if r["status"] == "primary_new"]
    assert candidate["official_echo_collection"] == ZARR
    dk, sea = water_masks()
    product, = [g for key, _, g in catalog() if key == ZARR]
    common = product.intersection(sea)
    areas = {}
    for key, poly in (("sea",common),("danish_sea",common.intersection(dk))):
        poly = segmentize(poly, 0.01)
        a, b = [transform(Transformer.from_crs(4326,crs,always_xy=True).transform,poly).area/1e6
                for crs in (3035,6933)]
        assert abs(a-b) < 0.001
        expected = (inventory["primary_whole_raw_ocean_km2"] if key == "sea"
                    else float(candidate["danish_sea_overlap_km2"]))
        assert round(a,2) == expected
        areas[key] = {"epsg3035_km2": a, "epsg6933_km2": b}
    ins = load("instrument.json")
    nbursts = 0
    samples = 0
    for swath in ins["per_swath"].values():
        assert sum(swath["echo_shape_counts"].values()) == swath["bursts"]
        nbursts += swath["bursts"]
        for dims,n in swath["echo_shape_counts"].items():
            rows,cols = map(int,dims.split("x"))
            samples += n*rows*cols
        assert 0 <= swath["with_catalog_danish_sea"] <= swath["with_catalog_sea"] <= swath["bursts"]
    assert (nbursts,samples) == (ins["total_bursts"],ins["total_samples"])
    actual = load("civilian_counts.json")
    for table in actual["scopes"].values():
        windows = [table["bracket_counts"][k] for k in ("15","30","60")]
        assert windows == sorted(windows) and sum(table["categories_at_30s"].values()) == windows[1]
    store(HERE/"verification.json",dict(all_145_rows_counted_once=True, radar_dimensions_conserved=True,
          category_and_window_counts_conserved=True, alternate_projection_area_check=areas,
          scope="Checks geometry and aggregate consistency. No RD detections or individual broadcast read."))


if __name__ == "__main__":
    main()

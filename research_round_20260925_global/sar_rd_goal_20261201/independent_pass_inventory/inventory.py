"""Inventory actual RAW product footprints, Danish marine jurisdiction and real sea polygons."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from urllib.parse import urlencode

import numpy as np
from shapely import make_valid, segmentize
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union

from fetch_public import CACHE, DAY, EEZ, HERE, OCEAN, ZARR, metadata

sys.path.insert(0, str(CACHE / "deps"))
sys.path.insert(0, str(HERE.parent / "tools_local"))
from pyproj import Transformer
sys.path.insert(0, str(HERE.parent / "new_public_intake"))
import catalog as nasa

PROJECT = Transformer.from_crs(4326, 3035, always_xy=True).transform
REGION = box(-32, 38, 42, 72)
COPERNICUS = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products?"


def store(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def projected(geometry):
    # Intersect in the catalogue coordinate system. Subdivide long polygon edges
    # in degrees before interpreting the boundary in the equal-area projection.
    return transform(PROJECT, segmentize(geometry, 0.01))


def name_match(name, item):
    sat, _, _, _, _, start, end, orbit, take = item[:-5].upper().split("-")
    return name.startswith(sat + "_IW_RAW__") and f"_{start}_{end}_{orbit}_{take}_" in name


def regional_rings(rings):
    polygons = []
    for ring in rings:
        xy = np.array(ring)
        lon = np.rad2deg(np.unwrap(np.deg2rad(xy[:, 0])))
        lon -= 360 * np.floor((lon.mean() + 180) / 360)
        poly = make_valid(Polygon(np.column_stack((lon, xy[:, 1])))).intersection(REGION)
        if not poly.is_empty:
            polygons.append(poly)
    return unary_union(polygons)


def catalog():
    names = sorted(x["path"] for x in json.loads(nasa.get(
        nasa.HF + "/api/buckets/" + nasa.BUCKET + "/tree?recursive=false&limit=1000"
    )) if x["path"].endswith(".zarr"))
    assert len(names) == len(set(names)) == 145
    keys = [(n.split("-")[0], n.split("-")[5]) for n in names]
    def chunk(i):
        path = CACHE / f"cmr{i // 10}.json"
        if not path.exists():
            store(path, nasa.lookup(keys[i:i + 10]))
        return json.loads(path.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(4) as pool:
        raw = {k: v for batch in pool.map(chunk, range(0, len(keys), 10)) for k, v in batch.items()}
    results = []
    for name in names:
        candidates = [r for k, r in raw.items() if name_match(k, name)]
        if candidates:
            row, = candidates
            geometry = regional_rings(row["points"])
            source = "NASA_CMR"
        else:
            sat, _, _, _, _, start, *_ = name[:-5].upper().split("-")
            query = {"$filter": f"startswith(Name,'{sat}_IW_RAW') and contains(Name,'{start}')",
                     "$select": "Name,GeoFootprint"}
            data = metadata("cdse_" + start + ".json", COPERNICUS + urlencode(query))
            row, = [r for r in data["value"] if name_match(r["Name"], name)]
            assert row["GeoFootprint"]["type"] == "Polygon"
            geometry = regional_rings(row["GeoFootprint"]["coordinates"])
            source = "Copernicus_OData"
        results.append((name, source, geometry))
    return results


def water_masks():
    record, = metadata("vliz.json", EEZ)["features"]
    assert int(record["properties"]["mrgid"]) == 5674
    dk = make_valid(shape(record["geometry"]))
    polygons = metadata("ocean.json", OCEAN)["features"]
    sea = unary_union([make_valid(shape(x["geometry"])).intersection(REGION) for x in polygons])
    return dk, sea


def main():
    dk, sea = water_masks()
    jurisdiction = projected(dk)
    coastal_band = jurisdiction.buffer(200_000)
    rows = []
    rc = {}
    for name, source, region in catalog():
        date = name.split("-")[5][:8]
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        ocean_part = region.intersection(sea)
        address = projected(ocean_part)
        area = projected(ocean_part.intersection(dk)).area / 1e6
        expanded = address.intersection(coastal_band).area / 1e6
        assert 0 <= area <= expanded + 0.001
        if area > 0:
            old_orbit = name.startswith("s1a-") and name.split("-")[7] == "053265"
            status = "previous_pass" if date == "2024-04-03" or old_orbit else "primary_new"
        elif expanded > 0:
            status = "200km_sensitivity_only"
        else:
            status = "outside_both_marine_screens"
        rows.append(dict(official_echo_collection=name, footprint_catalog=source,
                         polarization=name.split("-")[4].upper(), date_utc=date,
                         orbit=name.split("-")[7], status=status,
                         danish_sea_overlap_km2=round(area, 2),
                         sea_within_200km_of_domain_km2=round(expanded, 2)))
        if name == ZARR:
            rc = dict(raw=region, dk=dk, sea=sea)
    assert rc and len(rows) == 145 and len({r["official_echo_collection"] for r in rows}) == 145
    with (HERE / "inventory.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    primary = [r for r in rows if r["status"] == "primary_new"]
    assert len(primary) == 1 and primary[0]["date_utc"] == DAY
    store(HERE / "inventory.json", dict(total=len(rows),
          distinct_absolute_platform_orbits=len({(r["official_echo_collection"][:3],r["orbit"]) for r in rows}),
          catalog_counts=Counter(r["footprint_catalog"] for r in rows),
          status_counts=Counter(r["status"] for r in rows),
          screened=[r for r in rows if r["status"] != "outside_both_marine_screens"],
          primary_whole_raw_ocean_km2=round(projected(rc["raw"].intersection(sea)).area/1e6,2),
          projection="EPSG:3035, catalogue lon/lat polygon intersections with maximum 0.01 degree edge segments",
          scope="Projected nominal whole-product coverage. Water boundary and 200 km sensitivity are not an AIS reception map."))


if __name__ == "__main__":
    main()

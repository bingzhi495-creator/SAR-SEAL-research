"""Check nominal catalogue coverage separately from actual ocean grid measurements."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import requests
import shapely

from audit_rvl import OFFSETS, ROOT, center_xy, read_calls
from early_reference import inverse_utm
from source import PRODUCTS, archive_url
from west_repeat_pass_coherence.probe import ORIGINAL_HIGH

CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def read_records():
    names = {
        product + ".SAFE" for day_products in PRODUCTS.values() for product in day_products
    }
    by_name = " or ".join(f"Name eq '{name}'" for name in sorted(names))
    with requests.Session() as session:
        session.trust_env = False
        with session.get(
            CDSE,
            params={
                "$filter": f"Collection/Name eq 'SENTINEL-1' and ({by_name})",
                "$select": "Id,Name,GeoFootprint,ContentDate,ContentLength",
                "$top": 10,
            },
            stream=True, timeout=(7, 12),
        ) as response:
            response.raise_for_status()
            raw = response.raw.read(65_537, decode_content=True)
    if len(raw) > 65_536:
        raise ValueError("Product metadata request exceeded 64 KiB")
    rows = json.loads(raw)["value"]
    if len(rows) != len(names) or {row["Name"] for row in rows} != names:
        raise ValueError("Expected each exact official OCN product once")
    return {row["Name"].removesuffix(".SAFE"): row for row in rows}, len(raw)


def nominal_coverage(project, data):
    metadata, public_bytes = read_records()
    result = defaultdict(dict)
    for day, products in PRODUCTS.items():
        land = shapely.union_all(
            [
                shapely.make_valid(
                    shapely.from_geojson(json.dumps(metadata[product]["GeoFootprint"]))
                )
                for product in products
            ]
        )
        scopes = ("full", "sub") if day in ("20200824", "20200910") else ("full",)
        by_scope = {}
        for scope in scopes:
            calls, zone, origin = read_calls(data, project, day, scope)
            geography = center_xy(calls[calls[:, 0] >= ORIGINAL_HIGH], origin)
            lat_lon = inverse_utm((geography[:, None] + OFFSETS).reshape(-1, 2), zone)
            supported = shapely.covers(land, shapely.points(lat_lon[:, ::-1])).reshape(-1, len(OFFSETS))
            by_scope[scope] = {
                "candidates": len(supported),
                "nominal_center_east_north_west_south": supported.sum(axis=0).tolist(),
                "nominal_common": int(supported.all(axis=1).sum()),
            }
        result[day] = {
            "coverage": by_scope,
            "products": [
                {
                    "product": product, "catalogue_id": metadata[product]["Id"],
                    "published_utc_window": metadata[product]["ContentDate"],
                    "cdse_online_bytes": metadata[product]["ContentLength"],
                    "ceda_zip": archive_url(product),
                }
                for product in products
            ],
        }
    return {
        "cdse_metadata_decoded_bytes": public_bytes,
        "cdse_endpoint": CDSE,
        "offsets_m": OFFSETS.tolist(),
        "nominal_polygons_only": True,
        "reference_labels_opened": False,
        "days": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    results = nominal_coverage(args.project, args.data)
    (ROOT / "nominal.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

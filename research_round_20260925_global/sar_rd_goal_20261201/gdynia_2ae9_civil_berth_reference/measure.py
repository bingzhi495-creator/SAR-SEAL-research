"""Compare public civil berth markers to the locked 2AE9 search grid."""
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer


HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "gdynia_2ae9_blind_ocean"
sys.path.insert(0, str(BLIND))
import study as blind


LIGHTS = "https://www.wojtekzientara.pl/files/521.pdf#page=23"
MARKERS = {
    "english_quay_published_mooring": {
        "lon_lat": (18.55341, 54.52372),
        "source": "https://www.naviga.pl/komunikaty/",
        "citation": "NAVIGA notice 27/2018, plotted berth for Horyzont II in June 2018",
    },
    "english_quay_east_corner_light": {
        "lon_lat": (18 + 33.59 / 60, 54 + 31.45 / 60),
        "source": LIGHTS,
        "citation": "Polish light list 521, row 0344 / C 3023.4",
    },
    "wendy_quay_registered_center": {
        "lon_lat": (18.5596494961601, 54.5284058436802),
        "source": "https://pzgik.geoportal.gov.pl/prng/ObiektFizjograficzny/PL.PZGiK.204.PRNG.00000000-0000-0000-0000-000000229544-349870",
        "citation": "Polish public PRNG gazetteer, central point of Nabrzeże Wendy",
    },
    "slaskie_quay_east_corner_light": {
        "lon_lat": (18 + 33.58 / 60, 54 + 31.63 / 60),
        "source": LIGHTS,
        "citation": "Polish light list 521, row 0346 / C 3023",
    },
}
RADII = (100, 250, 500)
TO_GRID = Transformer.from_crs(4326, 6933, always_xy=True)


def qualify(cells, point):
    cell_size = 250
    cell_xy = cells * cell_size
    x, y = TO_GRID.transform(*point)
    centers_en = np.column_stack(blind.TO_UTM.transform(*(cell_xy + cell_size / 2).T))
    en = blind.WGS_UTM.transform(*point)
    center_distances = np.linalg.norm(centers_en - en, axis=1)
    smallest = np.clip(np.array([x, y]), cell_xy, cell_xy + cell_size)
    nearest_en = np.column_stack(blind.TO_UTM.transform(*smallest.T))
    clipped_distances = np.linalg.norm(nearest_en - en, axis=1)
    target_cell = tuple(np.floor(np.array([x, y]) / cell_size).astype(int))
    return {
        "anchor_in_actual_wet_grid": target_cell in set(map(tuple, cells)),
        "closest_cell_center_m": round(float(center_distances.min()), 1),
        "distance_to_nearest_grid_clamped_point_m": round(float(clipped_distances.min()), 1),
        "wet_cell_centers_within_m": {str(r): int(np.count_nonzero(center_distances <= r)) for r in RADII},
    }


def run():
    expected = blind.read(BLIND / "lock.json")
    previous, sources = blind.open_sources()
    masks, _, receipt = blind.geometry(previous, sources)
    assert receipt["domains"] == expected["domains"]
    assert receipt["exact_utc"] == expected["exact_utc"]
    report = {
        "exact_utc": expected["exact_utc"],
        "geometry_lock_sha256": blind.digest((BLIND / "lock.json").read_bytes()),
        "verified_domains": expected["domains"],
        "registered_infrastructure_coordinates": MARKERS,
        "all_domains": {
            domain: {name: qualify(cells, entry["lon_lat"]) for name, entry in MARKERS.items()}
            for domain, cells in masks.items()
        },
        "object_location_of_markers": "civil port infrastructure only",
        "echo_used": False,
        "confirmed_pass_time_ship_positives": None,
        "formal_detection_metrics": None,
    }
    output = HERE / "result.json"
    body = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    print(body)


if __name__ == "__main__":
    run()

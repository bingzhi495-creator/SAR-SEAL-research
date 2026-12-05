"""Read network-only Sentinel-1 focused tiles at geometry-only RD support sites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
import requests
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist


PRODUCT = "S1A_IW_GRDH_1SDV_20240403T052503_20240403T052528_053265_0674B9_B0C5"
ITEM = "https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/" + PRODUCT.rsplit("_", 1)[0]
ASSET_ROOT = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/4/3/IW/DV/" + PRODUCT
RAW_FIRST = "2024-04-03T05:25:04.544807Z"
RAW_LAST = "2024-04-03T05:25:05.610512Z"
GEO_EPSG, UTM_EPSG, ZONE = 6933, 32633, 33
OFFSETS = np.arange(-200, 201, 10)
GRID = np.stack(np.meshgrid(OFFSETS, OFFSETS), axis=-1)
CORE = ((GRID >= -100) & (GRID < 100)).all(axis=-1)


def catalog_validation():
    response = requests.get(ITEM, timeout=(8, 20), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError("Exact anonymous Earth Search item unavailable")
    item = response.json()
    props = item["properties"]
    times = [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in
             (props["start_datetime"], RAW_FIRST, RAW_LAST, props["end_datetime"])]
    if (props["sat:absolute_orbit"] != 53265 or int(props["s1:datatake_id"]) != int("0674B9", 16)
            or props["sar:instrument_mode"] != "IW" or times != sorted(times)):
        raise ValueError("Unexpected same-acquisition catalogue time or track")
    for pol in ("vv", "vh"):
        if not item["assets"][pol]["href"].endswith(f"/{PRODUCT}/measurement/iw-{pol}.tiff"):
            raise ValueError(f"Wrong matching focused asset for {pol}")
    return len(response.content), [x.isoformat() for x in times]


def sample_pol(PolarGRD, pol, positions, no_cache):
    reader = PolarGRD(PRODUCT, f"{ASSET_ROOT}/measurement/iw-{pol.lower()}.tiff",
                      f"{ASSET_ROOT}/annotation/iw-{pol.lower()}.xml", ZONE,
                      no_cache, polarization=pol, fetch=True, max_network_bytes=12 << 20)
    _, _, values = reader.sample(positions)
    return values.reshape(positions.shape[:-1]), reader.receipt


def candidates(values, positions):
    radius = np.linalg.norm(positions - positions[20, 20], axis=-1)
    guard = values[(radius >= 80) & (radius <= 150)]
    if not np.isfinite(guard).all():
        return None
    signal = np.where(np.isfinite(values), values, -np.inf)
    maxima = (signal == maximum_filter(signal, 3)) & CORE
    return positions[maxima & (signal >= np.median(guard) + 8)]


def run(project, input_grid, output):
    sys.path.insert(0, str(project / "west_grd_polar_contrast"))
    from polar_reader import PolarGRD

    packet = input_grid.read_bytes()
    setup = json.loads(packet)
    coordinates = np.asarray(setup["centers_6933"], dtype=float)
    if (coordinates.shape != (18, 2) or setup["epsg"] != GEO_EPSG or setup["cell_size_m"] != 500
            or len(np.unique(coordinates, axis=0)) != len(coordinates) or not np.isfinite(coordinates).all()):
        raise ValueError("Expected exactly the 18 reported shared beam-support grid cells")
    order = np.lexsort((coordinates[:, 1], coordinates[:, 0]))
    ranks = np.rint(np.linspace(0, len(order) - 1, 4)).astype(int)
    locations = coordinates[order[ranks], None, None, :] + GRID
    transformer = Transformer.from_crs(GEO_EPSG, UTM_EPSG, always_xy=True)
    positions = np.stack(transformer.transform(locations[..., 0], locations[..., 1]), -1)
    bytes_read, utc_values = catalog_validation()
    no_cache = output.parent / "absent_focused_cache"
    if no_cache.exists() or no_cache.is_symlink():
        raise ValueError("This reference assay is in-memory only")
    with ThreadPoolExecutor(max_workers=2) as pool:
        (vv, vv_receipt), (vh, vh_receipt) = pool.map(
            lambda pol: sample_pol(PolarGRD, pol, positions, no_cache), ("VV", "VH"))

    windows = []
    for rank, a, b, where in zip(ranks, vv, vh, positions):
        v, h = candidates(a, where), candidates(b, where)
        matched = None
        if v is not None and h is not None:
            pairs = csr_matrix(cdist(v, h) <= 30)
            matched = int(np.count_nonzero(maximum_bipartite_matching(pairs) >= 0))
        windows.append(dict(easting_rank=int(rank), samples=int(a.size),
                            vv_valid=int(np.isfinite(a).sum()), vh_valid=int(np.isfinite(b).sum()),
                            common_valid=int((np.isfinite(a) & np.isfinite(b)).sum()),
                            vv_peaks=None if v is None else len(v),
                            vh_peaks=None if h is None else len(h), common_peaks=matched))

    result = dict(focused_product=PRODUCT, catalogue_bytes=bytes_read, checked_times=utc_values,
                  geometry_grid_sha256=sha256(packet).hexdigest(), window_summaries=windows,
                  polar_receipts={"VV": vv_receipt, "VH": vh_receipt},
                  image_and_point_labels_saved=False, formal_scoring=False)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("input_grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.project, args.input_grid, args.output)

"""Report anonymized three-window distances after checking the fixed ranking lock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from blind_three import POOL_NAMES, CENTRAL_NAMES, FRACTIONS
from score import RADII, notice


def closest(mask, origin, basis, spacing, i, j, target, projection):
    x0, y0 = max(0, i-10), max(0, j-10)
    rows, cols = np.nonzero(mask[y0:j+11, x0:i+11])
    if not len(rows):
        return None
    ij = np.column_stack((cols+x0,rows+y0))
    xyz = origin + spacing * ij @ basis
    xy = np.column_stack(projection.transform(*xyz.T)[:2])
    return float(np.min(np.linalg.norm(xy - target, axis=1)))


def score(research, bank, lock, protocol, output):
    sys.path.insert(0, str(research / "tools_local"))
    from pyproj import Transformer
    receipt = json.loads(lock.read_bytes())
    key = sha256(bank.read_bytes()).hexdigest()
    assert receipt["lock_sha256"] == key
    protocol_key = sha256(protocol.read_bytes()).hexdigest()
    assert receipt["protocol_sha256"] == protocol_key
    assert lock.stat().st_mtime_ns >= bank.stat().st_mtime_ns >= protocol.stat().st_mtime_ns
    lon, lat, html = notice()
    cart = Transformer.from_crs(4326, 4978, always_xy=True)
    projection = Transformer.from_crs(4978, 32631, always_xy=True)
    ecef = np.asarray(cart.transform(lon, lat, 0.))
    ship = np.asarray(projection.transform(*ecef)[:2])
    with np.load(bank, allow_pickle=False) as archive:
        origin = archive["first_grid_point"]
        basis = archive["basis"]
        spacing = receipt["spacing_m"]
        coords = ((ecef - origin) @ basis.T) / spacing
        i, j = np.rint(coords).astype(int)
        geometric_distance = {}
        for fraction, mask in zip(FRACTIONS, archive["support"], strict=True):
            geometric_distance[str(fraction)] = closest(mask, origin, basis, spacing, i, j, ship, projection)
        jointly = closest(archive["core"], origin, basis, spacing, i, j, ship, projection)
        candidates = {}
        for name in POOL_NAMES + CENTRAL_NAMES:
            points = archive[name]
            ds = np.linalg.norm(points[:, 1:] - ship, axis=1)
            bins = {}
            for rad in RADII:
                hits = np.flatnonzero(ds <= rad)
                bins[str(rad)] = dict(best_rank=int(hits[0]+1) if len(hits) else None,
                                      within_top20=int((hits < 20).sum()),
                                      within_z4=int((points[hits, 0] >= 4).sum()))
            candidates[name] = dict(by_radius_m=bins, nearest_candidate_m=float(ds.min()) if len(ds) else None,
                                    nearest_top20_m=float(ds[:20].min()) if len(ds) else None)
    result = dict(reference_count=1, reference_role="civil hull reported remaining at original anchorage",
                  closest_support_window_m=geometric_distance, closest_common_score_grid_m=jointly,
                  reference_html_sha256=html, lock_sha256=key, protocol_sha256=protocol_key, by_arm=candidates)
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("research", "bank", "lock", "protocol", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    score(args.research, args.bank, args.lock, args.protocol, args.output)


"""Evaluate only aggregate distances to an independent navigation reference after bank lock."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import requests
from bs4 import BeautifulSoup

NOTICE = "https://www.trinityhouse.co.uk/notice-to-mariners/9/2025-stena-immaculate-humber-estuary"
ARMS = ("true_rd", "opposite_doppler", "plus_16_doppler_bins")
RADII = (50, 120, 200)


def notice():
    with requests.Session() as source:
        source.auth = lambda r: r
        with source.get(NOTICE, timeout=(7, 12), stream=True) as reply:
            reply.raise_for_status()
            raw = reply.raw.read(262_145, decode_content=True)
    assert len(raw) <= 262_144
    text = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
    match = re.search(r"Latitude\s+(\d+)\s*°\s*(\d+(?:\.\d+)?)\s*['’′]\s*N\.?\s*,\s*Longitude\s+(\d+)\s*°\s*(\d+(?:\.\d+)?)\s*['’′]\s*E", text)
    if match is None:
        raise ValueError("Cannot verify the cited text reference")
    dlat, mlat, dlon, mlon = map(float, match.groups())
    return dlon + mlon/60, dlat + mlat/60, sha256(raw).hexdigest()


def score(research, bank, lock, protocol, output):
    sys.path.insert(0, str(research / "tools_local"))
    from pyproj import Transformer
    r = json.loads(lock.read_bytes())
    key = sha256(bank.read_bytes()).hexdigest()
    assert r["lock_sha256"] == key
    assert lock.stat().st_mtime_ns >= bank.stat().st_mtime_ns >= protocol.stat().st_mtime_ns
    lon, lat, source_hash = notice()
    z = np.load(bank, allow_pickle=False)
    cart = Transformer.from_crs(4326, 4978, always_xy=True)
    projected = Transformer.from_crs(4978, 32631, always_xy=True)
    ecef = np.asarray(cart.transform(lon, lat, 0.))
    origin = z["first_grid_point"]
    basis = z["basis"]
    ship = np.asarray(projected.transform(*ecef)[:2])
    spacing = r["spacing_m"]
    coords = ((ecef - origin) @ basis.T) / spacing
    i, j = np.rint(coords).astype(int)
    core = z["core"]
    candidates = {}
    for name in ARMS:
        points = z[name]
        distance = np.linalg.norm(points[:, 1:] - ship, axis=1)
        ranks = {}
        for rad in RADII:
            hits = np.flatnonzero(distance <= rad)
            ranks[str(rad)] = dict(best_rank=int(hits[0]+1) if len(hits) else None,
                                   within_top20=int((hits < 20).sum()),
                                   within_z4=int((points[hits, 0] >= 4).sum()))
        candidates[name] = dict(by_radius_m=ranks, nearest_candidate_m=float(distance.min()),
                                nearest_top20_candidate_m=float(distance[:20].min()))
    rows, cols = np.nonzero(core[max(0, j-10):j+11, max(0, i-10):i+11])
    if len(rows):
        ij = np.column_stack((cols+max(0,i-10),rows+max(0,j-10)))
        neighborhood = origin + spacing * ij @ basis
        near = np.column_stack(projected.transform(*neighborhood.T)[:2])
        nearest = float(np.min(np.linalg.norm(near - ship, axis=1)))
    else:
        nearest = None
    measured = dict(reference_count=1, nominal_point_role="civil hull reported remaining at original anchorage",
                    absolute_position_uncertainty_reported_by_source=False,
                    closest_grid_center_estimable=nearest is not None,
                    nearest_joint_grid_center_m=nearest,
                    receiver_order_of_evidence="bank and protocol hashed before independent notice reread",
                    reference=NOTICE, reference_html_sha256=source_hash, lock_sha256=key,
                    protocol_sha256=sha256(protocol.read_bytes()).hexdigest(), by_arm=candidates)
    with output.open("x", encoding="utf8") as f:
        json.dump(measured, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(measured, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("research", "bank", "lock", "protocol", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    score(args.research, args.bank, args.lock, args.protocol, args.output)


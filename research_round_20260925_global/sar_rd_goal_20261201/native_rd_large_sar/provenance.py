"""Validate publisher metadata and aggregate proximity to public pretraining patch centres."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REV = "78659dc90b7b27c97bd381380f8dcbb834c64359"
MODEL = "torchgeo/resnet50_sentinel1_all_moco"
SHA = "906e4356da0ff06ce0388cba50dd4f310ba6abbee706c5303c129d8aead98082"
CENTRES_SHA = "e9e5e5d3d7ba977efbc19785cb5362aee412d9c66a3864ef0fae524c5d1a94f5"
EARTH_M = 6371008.8


def xyz(lat, lon):
    phi, lam = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)))


def publish_check(cache, root):
    tree_url = f"https://huggingface.co/api/models/{MODEL}/tree/{REV}"
    card_url = f"https://huggingface.co/{MODEL}/raw/{REV}/README.md"
    with requests.Session() as session:
        session.auth = lambda request: request
        tree = session.get(tree_url, timeout=35)
        tree.raise_for_status()
        card = session.get(card_url, timeout=35)
        card.raise_for_status()
    entry = next(r for r in tree.json() if r["path"] == "resnet50_sentinel1_all_moco.pth")
    local = root / "foundation_rerank/private/s1_moco.pth"
    assert entry["lfs"]["oid"] == SHA == hashlib.sha256(local.read_bytes()).hexdigest()
    assert entry["size"] == local.stat().st_size == 94349125
    assert "cc-by-4.0" in card.text.lower() and "ssl4eo" in card.text.lower()
    centres_file = root / "foundation_rerank/private/s12_locations.csv"
    assert hashlib.sha256(centres_file.read_bytes()).hexdigest() == CENTRES_SHA
    centres = np.loadtxt(centres_file, delimiter=",")
    assert centres.shape == (251079, 3) and len(np.unique(centres[:, 0])) == 251079
    assert np.max(np.abs(centres[:,1])) <= 180 and np.max(np.abs(centres[:,2])) <= 90
    with np.load(cache / "native_rd_focus_transfer/paired.npz") as z:
        points = xyz(z["lat"], z["lon"])
        day = z["day"]
    chord = cKDTree(xyz(centres[:, 2], centres[:, 1])).query(points)[0]
    distance_km = (2*EARTH_M/1000)*np.arcsin(np.clip(chord/2, 0, 1))
    scopes = dict(all=np.ones(len(points), dtype=bool), train=day<"20200701",
                  calibration=np.isin(day,("20200706","20200719")), late=day>="20200724")
    scopes.update({d:day==d for d in sorted(set(day))})
    counts = {}
    radius = 2.64/(2**.5)
    for k, m in scopes.items():
        dist = distance_km[m]
        counts[k] = dict(n=len(dist), within_nominal_half_diagonal=int((dist<=radius).sum()),
                         within_5km=int((dist<=5).sum()), nearest_km=float(dist.min()),
                         median_km=float(np.median(dist)))
    info = dict(source="SSL4EO-S12 first release", paper="https://arxiv.org/html/2211.07044",
                author_repository="https://github.com/DLR-MF-DAS/SSL4EO-S12",
                source_codec="https://github.com/DLR-MF-DAS/SSL4EO-S12/blob/bc0454331f627c248b505423b495adc12558838d/src/benchmark/pretrain_ssl/datasets/SSL4EO/ssl4eo_dataset.py",
                patch_centres_url="https://drive.google.com/file/d/1RyJnGznSbMparS88BhHkXxETf0K-qYqI/view",
                published_centres=251079, temporal_views_per_location=4, nominal_side_km=2.64,
                source_units="Sentinel-1 GRD sigma-nought in dB, resampled at 10 m, VV and VH",
                source_exact_optimizer_exposure=None, publisher_tree=tree_url, publisher_card=card_url,
                pinned_revision=REV, publisher_sha256=SHA, local_sha256=SHA, checkpoint_bytes=entry["size"],
                card_cc_by_4_0=True, source_centres_sha256=CENTRES_SHA,
                nominal_half_diagonal_km=radius, aggregate_nearest_source_centre=counts,
                scope="point-to-centre spherical distances; cannot establish shared acquisitions or image footprint intersections")
    (HERE/"source_check.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent)))
    a = parser.parse_args()
    publish_check(a.cache, a.root)


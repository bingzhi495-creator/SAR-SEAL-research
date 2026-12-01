"""Recover each admitted anonymized window centre by exact reproduction of both cached images."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
sys.path.insert(0, str(ROOT / "gfw_candidate_transfer"))
import target


def locate(day, tiles):
    with np.load(target.LOCAL / (day+".npz")) as z:
        base, y, foc, rd = [z[k] for k in ("base", "y", "focused", "rd")]
    by_score = defaultdict(list)
    for i, v in enumerate(base):
        by_score[v].append(i)
    coords = np.full((len(y), 2), np.nan)
    for key, xml, sfile, rfile, proposed, _, _ in tiles:
        scores = np.asarray(proposed["scores"])
        boxes = np.asarray(proposed["boxes"]).reshape(-1, 4)
        indices = [j for j, v in enumerate(scores) if v in by_score]
        if not indices:
            continue
        grid = target.Grid(xml)
        sf, rr = target.power(sfile), target.power(rfile)
        for j in indices:
            cx, cy = (boxes[j, :2] + boxes[j, 2:]) / 2
            lattice = grid.grid(cx, cy)
            if lattice is None:
                continue
            views = [target.window(x, lattice) for x in (sf, rr)]
            if any(v is None for v in views):
                continue
            a, b = [target.ranks(v) for v in views]
            for i in by_score[scores[j]]:
                if np.array_equal(a, foc[i]) and np.array_equal(b, rd[i]):
                    lat, lon = grid.geo(cx, cy)
                    assert not np.isfinite(coords[i]).any() or np.allclose(coords[i], (lon, lat), atol=1e-10, rtol=0)
                    coords[i] = lon, lat
    assert np.isfinite(coords).all(), (day, int(np.isfinite(coords[:,0]).sum()), len(y))
    return coords, y


def main(data):
    cache = data / HERE.name
    cache.mkdir(exist_ok=True)
    dates = target.early()
    dates.update({d:target.held(d) for d in ("20200824", "20200910")})
    info = {}
    for day, (_, tiles) in dates.items():
        coords, y = locate(day, tiles)
        np.savez_compressed(cache / (day+".npz"), lonlat=coords, y=y)
        info[day] = dict(paired_windows=len(y), exact_in_both_views=len(coords), ships=int(y.sum()))
        print(day, len(y), flush=True)
    (HERE / "locations_check.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)

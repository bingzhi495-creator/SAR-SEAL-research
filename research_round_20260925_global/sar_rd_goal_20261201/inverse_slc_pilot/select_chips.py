"""Select ten already paired early VH chips by metadata, without image or RD values."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from rc_geolocation import ChipGeometry


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, z):
    p.write_text(json.dumps(z, indent=2) + "\n", encoding="utf8")


def main():
    records = read(ROOT / "rolling_origin/private/train_records.json")
    sizes = {
        str(r["patch"]): r["native_shape"]
        for r in read(
            ROOT / "chart_detection/charts_private/train/index_private.json")
    }
    groups = defaultdict(list)
    for row in records:
        k, s = row["id"], row["scene"]
        assert s.split("_")[5] < "20200701"
        root = ET.parse(
            ROOT /
            f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
        g = ChipGeometry.from_metadata(
            root, ROOT / "engineering_local/safe_annotations", sizes[k])
        y, x = np.meshgrid([64, 256, 448], [64, 256, 448], indexing="ij")
        if np.all(g.valid(g.pulse(y), x)):
            groups[s].append(
                (int(k), root.findtext("SARData/SLCSwath"), sizes[k][0],
                 Polygon(zip(g.longitudes, g.latitudes))))
    assert len(groups) == 5
    pairs = {}
    for s, eligible in groups.items():
        matched = [(a, b) for a, b in combinations(sorted(eligible), 2)
                   if a[1] == b[1] and not a[3].intersects(b[3])]
        assert matched, "No complete same-swath control pair"
        a, b = min(matched,
                   key=lambda ab:
                   (abs(ab[0][2] - ab[1][2]), ab[0][0], ab[1][0]))
        pairs[s] = dict(ids=[str(a[0]), str(b[0])],
                        heights=[a[2], b[2]],
                        swath=a[1],
                        eligible_charts=len(eligible),
                        same_swath_nonoverlap_pairs=len(matched))
    save(
        OUT / "selection.json",
        dict(original_roster=len(records),
             products=pairs,
             chosen_before_signal_read=True))
    print(pairs, flush=True)


if __name__ == "__main__":
    main()

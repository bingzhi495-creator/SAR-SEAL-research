"""Match locked classical detections to the same independent historical references as the CNN."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from shapely import from_wkb
from shapely.ops import unary_union
from shapely.geometry import Point

from assess import admitted
from scan import HERE, GROUPS, read, write


def run(project, data):
    sys.path.insert(0, str(project / "denmark_rd_blind_search"))
    from associate import associate
    radar = HERE.parent / "norway_rd_search"
    local = data / radar.name / "private"
    meta = read(radar / "blind.json")
    saved = local / "blind_positions.npz"
    assert not meta["read_broadcast"] and hashlib.sha256(saved.read_bytes()).hexdigest() == meta["private_npz_sha256"]
    domains = {g: from_wkb((local / f"domain_{g}.wkb").read_bytes()) for g in GROUPS}
    for g in GROUPS:
        cnn = from_wkb((data / HERE.name / f"domain_{g}.wkb").read_bytes())
        assert domains[g].symmetric_difference(cnn).area < 1.0
    area = unary_union(list(domains.values())).area / 1e6
    assert abs(area - meta["union_km2"]) < 1e-7
    ref, counts, civilian = admitted(project, data, domains)
    result = {}
    with np.load(saved, allow_pickle=False) as source:
        assert set(source.files) == set(meta["reports"])
        for key in source.files:
            points = source[key]
            assert len(points) == meta["reports"][key]["n"]
            assert all(domains[int(g)].covers(Point(x, y)) for g, x, y in points)
            checks = {}
            for radius in (120, 200, 240):
                ids, distances = associate(points, ref, radius)
                checks[str(radius)] = dict(matched=len(ids), references_without_match=len(ref)-len(ids),
                                         alarms_without_matched_track=len(points)-len(ids),
                                         median_distance_m=float(np.median(distances)) if distances else None)
            result[key] = dict(alarms=len(points), match_radius_m=checks)
    write(HERE / "classical_results.json", dict(effective_area_km2=area,
          reference_contacts=counts, distinct_evaluable=len(ref), admitted_five_type_tracks=len(civilian),
          coextensive_with_cnn=True, blind_positions_sha256=meta["private_npz_sha256"], methods=result,
          true_precision=None, whole_sea_false_alarm_density=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    run(args.project, args.data)

"""Join historical civilian broadcasts only after all prespecified ocean grids have been completed."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

from prepare import HERE, LOCAL, ROOT, Transformer, roster
sys.path.insert(0, str(ROOT / "marine_observability"))
from assess_sea import aggregate, collect, grid, position, rank

OPERATORS = ("centre", "along_azimuth_corridor")


def summarize(pairs):
    return dict(evaluable=len(pairs), rd=aggregate([r[0] for r in pairs]),
                focused=aggregate([r[1] for r in pairs]),
                high_at_both=int(sum(a >= .95 and b >= .95 for a,b in pairs)),
                high_only_rd=int(sum(a >= .95 and b < .95 for a,b in pairs)),
                high_only_focused=int(sum(a < .95 and b >= .95 for a,b in pairs)))


def run():
    features, indices = roster()
    for i in indices:
        with (HERE / f"blind_{i}_120.json").open(encoding="utf8") as file:
            status = json.load(file)
            if status["group"] != i or status["used_ais"]:
                raise ValueError("Missing model-free blind ground map")
            for part in status["parts"]:
                if not (LOCAL / str(i) / ("sea_" + part["suffix"] + ".npz")).is_file():
                    raise ValueError("Missing blind-array grid")
    polygons = {i:shape(features[i]["geometry"]) for i in indices}
    region = prep(unary_union(list(polygons.values())).envelope.buffer(.05))
    tracks, crc = collect(ROOT / "new_public_intake/private/aisdk-2024-04-03.zip", region)
    transform = Transformer.from_crs(4326, 32633, always_xy=True)
    counts = Counter()
    first = {op:{} for op in OPERATORS}
    all_scores = defaultdict(list)
    groups = []
    for idx, polygon in polygons.items():
        info = features[idx]["properties"]
        obs_time = .5 * sum(datetime.fromisoformat(info[k]).timestamp() for k in ("raw_start","raw_end"))
        candidates = {}
        for key, series in tracks.items():
            point = position(series, obs_time)
            if point is not None and polygon.covers(Point(point)):
                candidates[key] = transform.transform(*point)
                counts[key] += 1
        support = json.loads((HERE / f"blind_{idx}_120.json").read_text())
        n_cells = sum(p["eligible_ocean_grid_cells"] for p in support["parts"])
        missed = Counter()
        by_op = defaultdict(list)
        if n_cells:
            xy, values = grid(idx, 12, HERE, LOCAL / str(idx))
            tree = cKDTree(xy)
            for key, coord in candidates.items():
                dist, i = tree.query(coord)
                if dist > .75 * 120 * np.sqrt(2):
                    missed["outside_eligible_sea_lattice"] += 1
                    continue
                ring = np.asarray(tree.query_ball_point(xy[i],2500))
                ring = ring[np.linalg.norm(xy[ring] - xy[i], axis=1) >= 750]
                for op in OPERATORS:
                    pair = []
                    for chan in ("power","reference"):
                        field = values[chan,op]
                        valid = field[ring][np.isfinite(field[ring])]
                        if np.isfinite(field[i]) and len(valid) >= 16:
                            pair.append(rank(field[i],valid))
                    if len(pair) == 2:
                        by_op[op].append(pair)
                        first[op].setdefault(key,pair)
                        all_scores[op].append(pair)
                    else:
                        missed[op+"_incomplete_neighborhood"] += 1
        else:
            missed["no_eligible_sea"] = len(candidates)
        groups.append(dict(group=idx, nominal_bracketed=len(candidates), sea_cells=n_cells,
                           exclusions=dict(missed), paired={op:summarize(by_op[op]) for op in OPERATORS}))
    result = dict(iw3_groups=indices, historical_broadcast_crc32=crc, group_records=groups,
                  overlap_candidate_burst_pairs=sum(counts.values()), unique_bracketed_in_nominal_footprints=len(counts),
                  candidates_in_multiple_bursts=sum(n > 1 for n in counts.values()),
                  first_evaluable_per_unique_candidate={op:summarize(list(first[op].values())) for op in OPERATORS},
                  all_evaluable_burst_pairs={op:summarize(all_scores[op]) for op in OPERATORS},
                  whole_sea_detection_precision=None, whole_sea_false_alarm_rate=None)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    run()

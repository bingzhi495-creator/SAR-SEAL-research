"""Count proximity to earlier labelled candidates without giving positions to a probe."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import shapely
import torch

from probe import BUDGETS, CAL, EARLY, LATER, OUT, PRIOR, PRIVATE, read_data, save
from target import Grid, early, held, xyz
from source import Net, metrics, predict
import json


def references_for_saved_rows(day, truth, tiles, rows):
    # A frozen score and a unique role-compatible geographic event recover each stored row.
    # Check uniqueness against all proposals, even those subsequently rejected by window support.
    lookup = defaultdict(set)
    values = set(zip(rows["base"], rows["y"]))
    class_free = {score for score, _ in values}
    tree = cKDTree(np.stack([r[1] for r in truth]))
    for key, xml, _, _, p, water, part in tiles:
        scores = np.asarray(p["scores"])
        b = np.asarray(p["boxes"]).reshape(-1, 4)
        selected = [i for i, v in enumerate(scores) if v in class_free]
        if not selected:
            continue
        xy = (b[selected, :2] + b[selected, 2:]) / 2
        lat, lon = Grid(xml).geo(xy[:, 0], xy[:, 1])
        inside = np.ones(len(xy), bool)
        if water is not None:
            pts = shapely.points(lon, lat)
            inside = shapely.covers(water, pts) & shapely.covers(part, pts)
        for i, valid, near in zip(selected, inside, tree.query_ball_point(xyz(lat, lon), 200)):
            if not valid or len(near) != 1:
                continue
            event = near[0]
            role = truth[event][0]
            if role in ("ship", "nonship"):
                lookup[(scores[i], int(role == "ship"))].add(event)
    ids = []
    for score, y in zip(rows["base"], rows["y"]):
        options = lookup[score, y]
        assert len(options) == 1, (day, "ambiguous score to reference", len(options))
        ids.append(next(iter(options)))
    assert ids == sorted(set(ids)), (day, "ordered reference identities differ")
    return np.stack([truth[i][1] for i in ids])


def main():
    torch.set_num_threads(2)
    data = read_data()
    early_rosters = early()
    xyz_by_day = {}
    for day, table in data.items():
        true, tiles = early_rosters[day] if day in EARLY else held(day)
        xyz_by_day[day] = references_for_saved_rows(day, true, tiles, table)
    previous = json.loads((OUT / "results.json").read_text(encoding="utf8"))
    net = Net()
    net.load_state_dict(torch.load(PRIOR / "private/model.pt", map_location="cpu", weights_only=True))
    zero = {d: predict(net, data[d]["rd"]) for d in (CAL, *LATER)}
    result = {}
    for budget in BUDGETS:
        tree = cKDTree(np.concatenate([xyz_by_day[d] for d in EARLY[:budget]]))
        masks = {day: tree.query(xyz_by_day[day], k=1)[0] <= 200 for day in (CAL, *LATER)}
        result[budget] = {}
        for group, days in [(d, (d, )) for d in (CAL, *LATER)] + [("later_three", LATER[1:])]:
            near = np.concatenate([masks[d] for d in days])
            y = np.concatenate([data[d]["y"] for d in days])
            records = {}
            for name, subset in (("within_200m", near), ("outside_200m", ~near)):
                counts = {"ship": int(y[subset].sum()), "nonship": int((1 - y[subset]).sum())}
                measures = {}
                for family in ("pretrained", "random"):
                    cal = previous["mean_probability"][str(budget)][family][CAL]["threshold"]
                    with np.load(PRIVATE / f"ensemble_{family}_{budget}.npz", allow_pickle=False) as f:
                        values = np.concatenate([f[d] for d in days])
                    measures[family] = metrics(y[subset], values[subset], cal)
                for family, values in (("original", np.concatenate([data[d]["base"] for d in days])),
                                       ("zero_shot", np.concatenate([zero[d] for d in days]))):
                    threshold = previous["references"][family][CAL]["threshold"]
                    measures[family] = metrics(y[subset], values[subset], threshold)
                counts["probe_metrics"] = measures
                records[name] = counts
            result[budget][group] = records
    save(OUT / "geography.json", result)


if __name__ == "__main__":
    main()

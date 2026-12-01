"""Build matched, physically resampled VH windows at already emitted blind proposals."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import shape
from shapely.prepared import prep
import tifffile
import torch

from source import LOCAL, OUT, Net, cut, metrics, predict, ranks, save

ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from score_ground import reference_by_product

CAL = "20200706"
EVAL = ("20200719", "20200724", "20200824", "20200910")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def xyz(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return 6371008.8 * np.stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)), axis=-1)


class Grid:

    def __init__(self, xml):
        corner = ET.parse(xml).getroot().find("ProcessingData/Corner_Coord")
        self.lat = np.fromstring(corner.findtext("Latitude"), sep=" ")
        self.lon = np.fromstring(corner.findtext("Longitude"), sep=" ")
        assert len(self.lat) == len(self.lon) == 4 and np.ptp(self.lon) < 1

    def geo(self, x, y):
        u, v = x / 511, y / 511

        def interp(h):
            return (1 - v) * ((1 - u) * h[0] + u * h[1]) + v * ((1 - u) * h[3] + u * h[2])

        return interp(self.lat), interp(self.lon)

    def grid(self, x, y):
        lat, lon = self.geo(x, y)
        py = self.geo(x, y + 1)
        px = self.geo(x + 1, y)
        scale = np.pi / 180 * 6371008.8
        east = scale * np.cos(np.deg2rad(lat))
        forward = np.array([[(px[1] - lon) * east, (py[1] - lon) * east],
                            [(px[0] - lat) * scale, (py[0] - lat) * scale]])
        inverse = np.linalg.inv(forward)
        delta = 5 * (np.arange(128, dtype="float32") - 63.5)
        dx = inverse[0, 0] * delta[None, :] - inverse[0, 1] * delta[:, None]
        dy = inverse[1, 0] * delta[None, :] - inverse[1, 1] * delta[:, None]
        xx, yy = (x + dx).astype("float32"), (y + dy).astype("float32")
        if xx.min() < 0 or yy.min() < 0 or xx.max() > 511 or yy.max() > 511:
            return None
        return xx, yy

    def corner_residual(self, x, y, grid):
        edge = ([0, 0, -1, -1], [0, -1, -1, 0])
        xx, yy = grid
        lat, lon = self.geo(x, y)
        la, lo = self.geo(xx[edge].astype("float64"), yy[edge].astype("float64"))
        scale = np.pi / 180 * 6371008.8
        en = np.column_stack(((lo - lon) * scale * np.cos(np.deg2rad(lat)), (la - lat) * scale))
        intended = 317.5 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
        return float(np.linalg.norm(en - intended, axis=1).max())


def window(power, grid):
    samples = cv2.remap(power, *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if samples.min() <= 0 or not np.isfinite(samples).all():
        return None
    return samples.reshape(32, 4, 32, 4).mean((1, 3))


def power(path):
    raw = tifffile.imread(path) if path.suffix == ".tiff" else np.load(path, allow_pickle=False)
    assert raw.shape == (512, 512)
    return np.square(np.abs(raw).astype("float32"))


def early():
    refs = defaultdict(dict)
    tiles = defaultdict(list)
    proposals = read(ROOT / "rolling_origin/private/train_boxes.json")
    records = read(ROOT / "rolling_origin/private/train_records.json")
    assert len(records) == len(proposals) == 328
    for r in records:
        key, scene = r["id"], r["scene"]
        xml = ROOT / f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml"
        for n, m in zip(ET.parse(xml).findall(".//List_of_ships/Ship"), r["objects"]):
            c = n.find("Centroid_Position")
            role = m["role"] if m["role"] in ("ship", "nonship") else "uncertain"
            assert m["event"] not in refs[scene]
            refs[scene][m["event"]] = (role,
                                       xyz(float(c.findtext("Latitude")),
                                           float(c.findtext("Longitude"))))
        tiles[scene].append(
            (key, xml, ROOT / f"slc_local/train/DB_OPENSAR_VD_{key}_SLC_VH.tiff",
             ROOT / "rolling_origin/private/train_vh" / (key + ".npy"), proposals[key], None, None))
    return {scene.split("_")[5][:8]: (list(refs[scene].values()), tiles[scene]) for scene in tiles}


def held(day):
    if day in (CAL, EVAL[0]):
        base = ROOT / "third_development_footprint/additional" / day / "private"
        data = ROOT / "third_development_signal/additional" / day / "private"
        focused = ROOT / "focused_ceiling/private" / day / "slc"
        proposals = read(ROOT / "rolling_proposals/expanded" / day / "private/zero100.json")
    else:
        base = data = ROOT / "later_acquisitions" / day / "private"
        focused = ROOT / "later_paired_focus/private" / day
        proposals = read(base / "base_zero100.json")
    selection = read(base / "selection.json")
    water = shape(read(base / "water_ne.geojson")["features"][0]["geometry"])
    sea_parts = {
        str(v["properties"]["id"]): shape(v["geometry"])
        for v in read(base / "searchable.geojson")["features"]
    }
    scene = selection["product"]
    truth = reference_by_product(base / "source.csv", {scene: prep(water)})[scene]
    ids = selection["chart_ids"]
    assert set(ids) == set(sea_parts) == set(proposals)
    entries = [(key, data / "native" / f"DB_OPENSAR_VD_{key}.xml", focused / (key + ".npy"),
                data / "images" / (key + ".npy"), proposals[key], water, sea_parts[key]) for key in ids]
    return truth, entries


def gather(day, truth, tiles):
    tree = cKDTree(np.array([r[1] for r in truth]))
    best = {}
    proposed = set()
    counts = Counter()
    for key, xml, slc, rd, p, water, part in sorted(tiles, key=lambda r: int(r[0])):
        geom = Grid(xml)
        scores = np.array(p["scores"])
        boxes = np.array(p["boxes"]).reshape(-1, 4)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        if len(scores) == 0:
            continue
        lat, lon = geom.geo(centers[:, 0], centers[:, 1])
        if water is None:
            inside = np.ones(len(scores), bool)
        else:
            pts = shapely.points(lon, lat)
            inside = shapely.covers(water, pts) & shapely.covers(part, pts)
        counts["emitted"] += len(scores)
        counts["on_search_domain"] += int(inside.sum())
        neighbours = tree.query_ball_point(xyz(lat, lon), 200)
        image = None
        for idx in np.argsort(-scores, kind="stable"):
            if not inside[idx] or len(neighbours[idx]) != 1:
                continue
            event = neighbours[idx][0]
            role = truth[event][0]
            if role not in ("ship", "nonship"):
                continue
            counts["unique_reference_candidate"] += 1
            proposed.add(event)
            if event in best and scores[idx] <= best[event][0]:
                continue
            coord = geom.grid(*centers[idx])
            if coord is None:
                continue
            if image is None:
                image = (power(slc), power(rd))
            a, b = (window(im, coord) for im in image)
            if a is not None and b is not None:
                best[event] = (float(scores[idx]), role == "ship", a, b,
                               geom.corner_residual(*centers[idx], coord))
    rows = [best[k] for k in sorted(best)]
    a, b = [np.stack([r[i] for r in rows]) for i in (2, 3)]
    np.savez_compressed(LOCAL / (day + ".npz"),
                        focused=ranks(a),
                        rd=ranks(b),
                        base=np.array([r[0] for r in rows]),
                        y=np.array([r[1] for r in rows], dtype=int))
    return {
        "charts":
        len(tiles),
        "truth":
        dict(Counter(r[0] for r in truth)),
        "events_with_single_reference_candidate":
        dict(Counter(truth[e][0] for e in proposed)),
        "events_with_paired_full_window":
        dict(Counter(truth[e][0] for e in best)),
        "candidates":
        dict(counts),
        "four_corner_internal_en_residual_m_p50_p95_max":
        np.percentile([r[4] for r in rows], [50, 95, 100]).tolist(),
        "focused_power_p01_p50_p99":
        np.percentile(a, [1, 50, 99]).tolist(),
        "rd_projected_power_p01_p50_p99":
        np.percentile(b, [1, 50, 99]).tolist()
    }


def prepare():
    dates = early()
    assert len(dates) == 5 and max(dates) < CAL
    dates.update({day: held(day) for day in (CAL, *EVAL)})
    summary = {day: gather(day, *data) for day, data in sorted(dates.items())}
    save("target_admission.json", summary)


def score():
    torch.set_num_threads(2)
    model = Net()
    model.load_state_dict(torch.load(LOCAL / "model.pt", map_location="cpu", weights_only=True))
    source_cut = read(OUT / "source.json")["source_single_band_threshold"]
    scores = {}
    for day in read(OUT / "target_admission.json"):
        with np.load(LOCAL / (day + ".npz"), allow_pickle=False) as d:
            scores[day] = {
                "focused": predict(model, d["focused"]),
                "rd": predict(model, d["rd"]),
                "original": d["base"],
                "constant": np.ones(len(d["base"])) * .5,
                "y": d["y"]
            }
    for group, dates in (("early_five", sorted(k for k in scores
                                               if k < CAL)), ("later_three", EVAL[1:])):
        scores[group] = {k: np.concatenate([scores[day][k] for day in dates]) for k in scores[CAL]}
    names = ("focused", "rd", "original", "constant")
    cuts = {k: cut(scores[CAL]["y"], scores[CAL][k]) for k in names}
    assert all(c is not None for c in cuts.values())
    output = {}
    for k, data in scores.items():
        output[k] = {
            name: {
                "july06_cut":
                metrics(data["y"], data[name], cuts[name]),
                "source_cut":
                metrics(data["y"], data[name], source_cut) if name in ("focused", "rd") else None
            }
            for name in names
        }
    gate = all(output[k]["rd"]["july06_cut"]["auroc"] >= .55 for k in (EVAL[0], "later_three"))
    leave_one_negative = {}
    for day in (CAL, EVAL[0]):
        item = scores[day]
        failures = np.flatnonzero(item["y"] == 0)
        summary = {}
        for name in names:
            values = []
            for j in failures:
                mask = np.arange(len(item["y"])) != j
                values.append(metrics(item["y"][mask], item[name][mask], cuts[name])["auroc"])
            summary[name] = [min(values), max(values)]
        leave_one_negative[day] = summary
    save(
        "target.json", {
            "thresholds_from_july06": cuts,
            "source_threshold": source_cut,
            "results": output,
            "descriptive_leave_one_negative_auroc_range": leave_one_negative,
            "advance_to_full_rerank": gate
        })


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()

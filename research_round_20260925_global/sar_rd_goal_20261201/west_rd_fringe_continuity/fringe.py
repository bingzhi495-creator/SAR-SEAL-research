"""Held-out anisotropic curvature continuation in ordinary projected RD power."""

import argparse
from collections import defaultdict
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
ARMS = ("original", "near_curvature", "rotated_fringe", "true_fringe")
VERTICES = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])


def normal(axis):
    return np.array([-axis[1], axis[0]])


def stencil(axis):
    """Offsets in 20 m grid units: the last longitudinal slot is held out."""
    along = np.array([-1., 1.])[:, None] * np.array([5., 6., 2.])
    across = np.array([-1., 0., 1.])
    return along[:, :, None, None] * axis + across[None, None, :, None] * normal(axis)


def curvature_features(samples):
    curve = samples[..., 1] - (samples[..., 0] + samples[..., 2]) / 2
    prediction = np.maximum(0, curve[..., :2].mean(axis=-1))
    held = curve[..., 2]
    gain = (2 * held * prediction - prediction**2).mean(axis=-1)
    near = np.maximum(held, 0).mean(axis=(1, 3))
    return np.stack((near, gain[:, 1], gain[:, 0]), axis=1)


@lru_cache(maxsize=4)
def direction(project, day):
    from pyproj import Transformer

    if day == DAYS[0]:
        source = project / "third_development_signal/additional/20200719/private/native"
    else:
        source = project / "later_acquisitions" / day / "private/native"
    epsg = 32632 if day == DAYS[0] else 32631
    projection = Transformer.from_crs(4326, epsg, always_xy=True)
    vectors = []
    for file in sorted(source.glob("DB_OPENSAR_VD_*.xml")):
        root = ElementTree.parse(file).getroot()
        if root.findtext("SARData/SARProduct").split("_")[5][:8] != day:
            continue
        notes = root.find("ProcessingData/Corner_Coord")
        latitude, longitude = (np.fromstring(notes.findtext(name), sep=" ")
                               for name in ("Latitude", "Longitude"))
        e, n = projection.transform(longitude, latitude)
        rc = np.stack((-n, e), axis=1)
        ray = rc[[3, 2]] - rc[[0, 1]]
        vectors.extend(ray / np.linalg.norm(ray, axis=1, keepdims=True))
    vectors = np.asarray(vectors)
    assert vectors.ndim == 2 and len(vectors) >= 20
    axis = np.median(vectors, axis=0)
    axis /= np.linalg.norm(axis)
    error = np.degrees(np.arccos(np.clip(vectors @ axis, -1, 1)))
    record = {"axis_rc": axis.tolist(), "corner_edges": len(vectors),
              "corner_axis_spread_deg": float(error.max())}
    if day in DAYS[:2]:
        official = json.loads((PUBLIC / "track_axis_center_training/geometry.json").read_text(encoding="utf-8"))
        check = float(np.degrees(np.arccos(np.clip(abs(axis @ official[day]["along_rc_unit"]), 0, 1))))
        assert check < 5
        record["difference_from_grd_axis_deg"] = check
    offsets = np.stack((stencil(axis), stencil(normal(axis))))
    vertices = np.floor(offsets).astype(int)[..., None, :] + VERTICES
    train = set(map(tuple, vertices[:, :, :2].reshape(-1, 2)))
    held = set(map(tuple, vertices[:, :, 2].reshape(-1, 2)))
    assert not train & held
    return offsets, record


def measure(project, data, day, calls):
    offsets, _ = direction(project, day)
    values = np.full((len(calls), 3, 2), np.nan)
    points = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(points, calls[:, 1:])
    groups = defaultdict(list)
    for index, (r, c) in enumerate(points // 512 * 512):
        groups[f"{r}_{c}.npz"].append(index)

    for name, ids in groups.items():
        with np.load(data / "dense_polar_channels" / day / name, allow_pickle=False) as bank:
            xy = points[ids] - bank["offset"]
            mask = bank["domain"]
            powers = np.stack((bank["vh"], bank["vv"]))
        assert mask[xy[:, 0], xy[:, 1]].all()
        loc = xy[:, None, None, None, None, :] + offsets
        bases = np.floor(loc).astype(int)
        nodes = bases[..., None, :] + VERTICES
        h, w = mask.shape
        r, c = nodes[..., 0], nodes[..., 1]
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c = r.clip(0, h - 1), c.clip(0, w - 1)
        accepted = (inside & mask[r, c]).all(axis=(1, 2, 3, 4, 5))
        if not accepted.any():
            continue
        fractions = (loc - bases)[accepted]
        weights = np.where(VERTICES, fractions[..., None, :], 1 - fractions[..., None, :]).prod(axis=-1)
        power = powers[:, r[accepted], c[accepted]]
        interpolated = (power * weights).sum(axis=-1).transpose(1, 2, 0, 3, 4, 5)
        assert np.isfinite(interpolated).all()
        values[np.asarray(ids)[accepted]] = curvature_features(interpolated)
    return values


def design(calls, values, arm):
    return np.column_stack((calls[:, 0], values[:, arm]))


def fit(r, project, data):
    all_y, all_calls, all_x = [], [], []
    receipt = {}
    for day in DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        calibration = r.engine.original(data, day, "full")
        assert not (set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, calibration[:, 1:])))
        indices, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        known = roles > 0
        calls, y = bank.calls[indices[known]], roles[known] == 2
        values = measure(project, data, day, calls)
        usable = np.isfinite(values).all(axis=(1, 2))
        all_y.append(y[usable])
        all_calls.append(calls[usable])
        all_x.append(values[usable])
        receipt[day] = {"ship": int(y[usable].sum()), "explicit_nonship": int((~y[usable]).sum()),
                        "calibration_center_overlap": 0, "direction": direction(project, day)[1]}
    target = np.concatenate(all_y)
    calls, readout = np.vstack(all_calls), np.concatenate(all_x)
    models, iterations = [], {}
    for arm, name in enumerate(ARMS[1:]):
        x = design(calls, readout, arm)
        scale = StandardScaler().fit(x)
        head = LogisticRegression(C=1., class_weight="balanced", max_iter=300)
        head.fit(scale.transform(x), target)
        iterations[name] = int(head.n_iter_[0])
        models.append((scale, head))
    receipt["fit_recipe"] = {"parameters_per_arm": 4, "solver": "lbfgs", "iterations": iterations}
    return models, receipt


def frames(r, cfar, project, data, day, models):
    calls = r.engine.original(data, day, "full")
    values = measure(project, data, day, calls)
    graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in DAYS[:2])
    support = np.isfinite(values).all(axis=(1, 2))
    readout = np.full((len(calls), len(models)), np.nan)
    for arm, (scale, clf) in enumerate(models):
        readout[support, arm] = clf.decision_function(scale.transform(design(calls[support], values[support], arm)))
    print(day, len(calls), int(support.sum()), direction(project, day)[1], flush=True)
    return graph, calls, readout


def run(project, data, destination):
    spec = spec_from_file_location("_fringe_replay", PUBLIC / "west_rd_path_prominence/path_prominence.py")
    replay = module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.ARMS = replay.scene.ARMS = ARMS
    replay.HERE = HERE
    replay.fit, replay.frames = fit, frames
    replay.run(project, data, destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify:
        from hashlib import sha256

        names = ("lock.json", "results.json")
        with TemporaryDirectory(prefix="verify_fringe_continuity_") as temporary:
            out = Path(temporary)
            run(args.project, args.data, out)
            assert all((out / n).read_bytes() == (HERE / n).read_bytes() for n in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n: sha256((HERE / n).read_bytes()).hexdigest() for n in names}
        }, indent=2) + "\n", encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(args.project, args.data, HERE)

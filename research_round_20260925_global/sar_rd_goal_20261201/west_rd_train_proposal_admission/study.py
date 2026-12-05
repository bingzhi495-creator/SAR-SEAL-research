"""Account for missed July training identities and verify raw support of new maxima."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724")
RADII = (50., 100., 200.)
FILES = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(rows):
    return sha256(np.asarray(rows, dtype="<f8").tobytes()).hexdigest()


def linked(points, events, roles, admitted, radius):
    """Return class aggregates and first descending-score unique row for each reference."""
    reference_tree = cKDTree(events)
    distances, ids = reference_tree.query(points, k=2)
    nearest = ids[:, 0]
    unique = (distances[:, 0] <= radius) & (distances[:, 1] > radius) & admitted[nearest]
    best = {}
    for idx in np.flatnonzero(unique):
        best.setdefault(int(nearest[idx]), int(idx))
    have_close = cKDTree(points).query(events)[0] <= radius
    unique_ref = np.zeros(len(events), dtype=bool)
    unique_ref[list(best)] = True
    clean_same_role_ambiguity = np.zeros(len(events), dtype=bool)
    ambiguous = points[distances[:, 1] <= radius]
    for neighbors in reference_tree.query_ball_point(ambiguous, radius):
        if all(admitted[neighbors]) and len(set(roles[neighbors])) == 1:
            clean_same_role_ambiguity[neighbors] = True
    report = {}
    for name, role in (("nonship", 1), ("ship", 2)):
        eligible = admitted & (roles == role)
        conflict = eligible & have_close & ~unique_ref
        report[name] = dict(references=int(eligible.sum()), none_near=int((eligible & ~have_close).sum()),
                            ambiguous_only=int(conflict.sum()), unique=int((eligible & unique_ref).sum()),
                            ambiguous_only_with_same_role_row=int((conflict & clean_same_role_ambiguity).sum()))
        assert report[name]["references"] == sum(report[name][k] for k in ("none_near", "ambiguous_only", "unique"))
    return report, best


def ordered(rows):
    return rows[np.lexsort((rows[:, 2], rows[:, 1], -rows[:, 0]))]


def suppress(rows, radius):
    ground = rows[:, 1:] * 20
    tree = cKDTree(ground)
    free = np.ones(len(rows), dtype=bool)
    kept = []
    for i in range(len(rows)):
        if free[i]:
            kept.append(i)
            free[tree.query_ball_point(ground[i], radius)] = False
    return rows[kept]


@torch.inference_mode()
def peaks(day, data, source, truth, nets, ordinary):
    root = data / "dense_polar_channels" / day
    groups = {key: [] for key in ("before9", "before5")}
    size = 0
    for name in read(ordinary(root / "grid.json"))["files"]:
        with np.load(ordinary(root / name), allow_pickle=False) as f:
            r0, c0 = f["offset"]
            sr, sc, n, m = f["core"]
            r, c = r0+sr, c0+sc
            if not truth.split(day, r, c):
                continue
            domain = f["domain"]
            rr, cc = np.ogrid[r:r+n, c:c+m]
            guarded = (rr % 512 >= 32) & (rr % 512 < 480) & (cc % 512 >= 32) & (cc % 512 < 480)
            valid = domain[sr:sr+n, sc:sc+m] & guarded
            if not valid.any():
                continue
            active = np.zeros_like(domain)
            active[sr:sr+n, sc:sc+m] = valid
            size += int(valid.sum())
            x = torch.from_numpy(np.stack((f["vh"], f["vv"]))[None])
        field = torch.stack([net(x) for net in nets]).mean(0)[0, 0].numpy()
        rr, cc = source.peak_indices(field, domain)
        use = active[rr, cc]
        rr, cc = rr[use], cc[use]
        groups["before9"].append(np.column_stack((field[rr, cc], r0+rr, c0+cc)))
        masked = np.where(domain, field, -np.inf)
        rr, cc = np.nonzero(active & (masked == maximum_filter(masked, size=5, mode="constant", cval=-np.inf)))
        groups["before5"].append(np.column_stack((field[rr, cc], r0+rr, c0+cc)))
    rows = {key: ordered(np.vstack(value).astype(float)) for key, value in groups.items()}
    rows["hard240"] = suppress(rows["before9"], 240.)
    rows["hard120"] = suppress(rows["before9"], 120.)
    return rows, size


def verify_original(day, data, rows, cells, ordinary):
    earlier = read(PUBLIC / "peak_aligned_identity" / "blind.json")[day]
    with np.load(ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz"), allow_pickle=False) as source:
        exact = source["train_calls"]
    with np.load(ordinary(data / "peak_aligned_identity" / f"{day}_blind.npz"), allow_pickle=False) as source:
        np.testing.assert_array_equal(exact, source["calls"])
    ours = rows["hard240"]
    reference = {tuple(rc): float(score) for score, *rc in exact}
    computed = {tuple(rc): float(score) for score, *rc in ours}
    assert reference.keys() == computed.keys(), (len(reference.keys()-computed.keys()),
                                                  len(computed.keys()-reference.keys()))
    error = max(abs(reference[key]-computed[key]) for key in reference)
    assert error < 2.e-5
    assert earlier["training_cells"] == cells and earlier["train_before_suppression"] == len(rows["before9"])
    rows["hard240"] = exact
    return dict(guarded_train_cells=cells, exact_prior_candidate_locations=len(exact),
                max_logit_delta_when_replayed_on_cpu=error,
                peaks={name: len(value) for name, value in rows.items()},
                sorted_commitments={name: digest(value) for name, value in rows.items()})


def assess(runtime, truth, vh, project, data, day, proposals):
    grid, events, roles, admitted = truth.product_truth(data, project, day)
    points = {name: truth.sphere(rows, grid) for name, rows in proposals.items()}
    profile, chosen = {}, {}
    for name, coords in points.items():
        by_radius = {int(r): linked(coords, events, roles, admitted, r) for r in RADII}
        profile[name] = {k: item[0] for k, item in by_radius.items()}
        chosen[name] = by_radius[200][1]
    baseline = profile["hard240"][200]
    prior = read(PUBLIC / "west_rd_unknown_score_anchor" / "intake.json")["early"][day]
    for local, old in (("nonship", "explicit_nonship"), ("ship", "ship")):
        assert baseline[local]["references"] == prior[old]["official_training_references"]
        assert baseline[local]["unique"] == prior[old]["references_with_unique_candidate"]

    novel = {}
    for name, pairs in chosen.items():
        rows = [(ref, idx) for ref, idx in pairs.items() if roles[ref] == 1 and ref not in chosen["hard240"]]
        novel[name] = [(tuple(proposals[name][idx, 1:]), float(np.linalg.norm(points[name][idx] - events[ref])))
                       for ref, idx in rows]
    to_measure = sorted({point for rows in novel.values() for point, _ in rows})
    available = vh.support_only(runtime, project, data, day, np.asarray(to_measure).reshape(-1, 2))
    reads = dict(zip(to_measure, available, strict=True))
    support = {}
    for name, new in novel.items():
        counts = {}
        for radius in RADII:
            in_radius = [point for point, distance in new if distance <= radius]
            counts[int(radius)] = dict(new_unique_nonship_highest_peaks=len(in_radius),
                                       with_measured_short_vh=int(sum(reads[point] for point in in_radius)))
        support[name] = counts
    return dict(geometry=profile, additional_nonships_from_unchanged_200m_unambiguity=support,
                distinct_proposed_positions_read=len(reads), measured_positions=int(available.sum()))


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input",
                                                    "ossdd_dense_detector", "")]
    runtime = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    source = load("ordinary_frozen_center_model", project / "ossdd_dense_detector" / "dense.py")
    truth = load("ordinary_training_truth", PUBLIC / "west_object_identity_factorization" / "inputs.py")
    vh = load("ordinary_training_short_vh", PUBLIC / "west_short_cnn_scene" / "vh_reader.py")
    ordinary = runtime.engine.audit.ordinary
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    nets = []
    for seed in source.SEEDS:
        net = source.CenterModel()
        net.net[0] = torch.nn.Conv2d(2, 12, 3, padding=1)
        net.load_state_dict(torch.load(ordinary(data / "dense_polar_channels" / f"aligned_{seed}.pt"),
                                       map_location="cpu", weights_only=True))
        nets.append(net.eval())
    proposals, receipts = {}, {}
    for day in DAYS:
        proposals[day], n = peaks(day, data, source, truth, nets, ordinary)
        receipts[day] = verify_original(day, data, proposals[day], n, ordinary)
        print(day, receipts[day]["peaks"], flush=True)
    lock = output / "lock.json"
    write(lock, dict(dates=receipts, protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                     reference_read_before_lock=False, formal_confirmation_scored=False))
    values = {day: assess(runtime, truth, vh, project, data, day, proposals[day]) for day in DAYS}
    write(output / "results.json", dict(dates=values, lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                                       formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Use --verify to preserve earlier aggregate results.")
    with TemporaryDirectory(prefix="train_replay_", dir=HERE) as work:
        stage = Path(work)
        run(args.project, args.data, stage)
        if args.verify:
            digests = {}
            for name in FILES:
                body = (stage / name).read_bytes()
                assert body == (HERE / name).read_bytes(), name
                digests[name] = sha256(body).hexdigest()
            write(HERE / "verification.json", dict(byte_exact=digests, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (stage / name).replace(HERE / name)


if __name__ == "__main__":
    main()


"""Re-score the full close grid for RF-visible, explicitly nonship references."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
WIDTHS = (.25, .5, 1.)
RADIUS = 50.
PAIR_RADIUS = 200.
HALO = 3
DAYS = ("20200719", "20200724")
FILES = ("intake.json",)
CAP = 96 << 20


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/path)))


def short_grid(truth, grid, events, roles, admitted):
    longitude = np.rad2deg(np.arctan2(events[:, 1], events[:, 0]))
    latitude = np.rad2deg(np.arctan2(events[:, 2], np.hypot(events[:, 0], events[:, 1])))
    targets = np.flatnonzero(admitted & (roles == 1))
    projected = truth.utm(longitude[targets], latitude[targets], grid.zone)
    col, row = np.floor((projected-grid.origin)/[20., -20.]).astype(int).T
    rr, cc = np.mgrid[-HALO:HALO+1, -HALO:HALO+1]
    coords = np.stack((row, col), axis=-1)[:, None, :] + np.column_stack((rr.ravel(), cc.ravel()))
    coords = coords.reshape(-1, 2)
    targets = np.repeat(targets, rr.size)
    d, near = cKDTree(events).query(grid(*coords.T), k=2)
    near_own = (near[:, 0] == targets) & (d[:, 0] <= RADIUS)
    guard = ((coords % 512 >= 32) & (coords % 512 < 480)).all(axis=1)
    clean = near_own & (d[:, 1] > PAIR_RADIUS) & guard
    counts = dict(reference_total=int((admitted & (roles == 1)).sum()),
                  reference_any_geometric=[int(len(np.unique(targets[x]))) for x in (near_own, clean)],
                  unique_guarded_cells_before_actual_water=int(clean.sum()))
    return coords[clean], targets[clean], d[clean, 0], counts


def visible_cells(rc, base, tile_file, r, day, truth):
    visible = np.zeros(len(rc), bool)
    available = set(read(r.engine.audit.ordinary(base/"grid.json"))["files"])
    for key, rows in tile_file(rc).items():
        if key not in available:
            continue
        with np.load(r.engine.audit.ordinary(base/key), allow_pickle=False) as archive:
            offset = archive["offset"]
            domain = archive["domain"]
        actual = np.asarray(rows)
        points = rc[actual]
        fitted = np.asarray([truth.split(day, y, x) for y, x in points])
        visible[actual] = fitted & domain[tuple((points-offset).T)]
    return visible


@torch.inference_mode()
def measure_day(calls, base, tile_file, r, packed, networks):
    result = np.empty(len(calls), float)
    for key, rows in tile_file(calls).items():
        with np.load(r.engine.audit.ordinary(base/key), allow_pickle=False) as archive:
            coords = calls[rows]-archive["offset"]
            fields = np.stack((archive["vh"], archive["vv"]))
        for start in range(0, len(rows), 32):
            where = np.asarray(rows[start:start+32])
            local = coords[start:start+32]
            patches = torch.from_numpy(np.stack([packed.patch(fields, n) for n in local]))
            values = torch.stack([net(patches) for net in networks]).mean(0)[:, 0, 25, 25]
            result[where] = values.numpy()
    if not np.isfinite(result).all():
        raise ValueError("The original detector must score every admitted point")
    return result


def support_counts(targets, margin, old, kept):
    records = {}
    for width in WIDTHS:
        subsets = (kept & (margin >= -width) & (margin < 0.), kept & (margin >= 0.) & (margin <= width))
        records[str(width)] = {
            kind: [dict(cells=int(mask.sum()), references=len(np.unique(targets[mask])))
                   for subset in subsets for mask in [subset & flag]]
            for kind, flag in (("not_previously_fitted", ~old), ("previously_fitted", old))
        }
    return records


def focus_metrics(values, xy):
    d = np.hypot(*xy.T)
    core = d <= 60.
    outer = (d >= 150.) & (d <= 200.)
    good = (np.isfinite(values[:, core]).mean(1) >= .9) & (np.isfinite(values[:, outer]).mean(1) >= .9)
    peaks = np.full((len(values), 2), np.nan)
    contrast = np.full(len(values), np.nan)
    if good.any():
        vv = values[good]
        index = np.argmax(np.where(np.isfinite(vv[:, core]), vv[:, core], -np.inf), axis=1)
        peaks[good] = xy[core][index]
        contrast[good] = vv[:, core][np.arange(len(vv)), index]-np.nanmedian(vv[:, outer], axis=1)
    return peaks, contrast, good


def focused(archive, day, grid, round_trip, targets, events):
    if not len(targets):
        return dict(reference_queries=0, joint=0)
    sys.path.insert(0, str(PUBLIC/"west_grd_polar_contrast"))
    from extract_polar import sampler

    record = read(PUBLIC/"west_grd_novelty/sources.json")[day]
    [asset] = record["groups"][2]
    assert grid.zone == record["zone"]
    chosen = events[targets]
    lon = np.rad2deg(np.arctan2(chosen[:, 1], chosen[:, 0]))
    lat = np.rad2deg(np.arctan2(chosen[:, 2], np.hypot(chosen[:, 0], chosen[:, 1])))
    coords = round_trip(lon, lat, grid.zone)
    east, north = np.mgrid[-200:201:10, -200:201:10]
    offsets = np.column_stack((east.ravel(), north.ravel()))
    offsets = offsets[(offsets**2).sum(1) <= 200**2]
    points = coords[:, None, :] + offsets
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(lambda k: sampler(asset, archive, grid.zone, points, k, CAP), ("VV", "VH")))
    (q, dbq, gq), (s, dbs, gs) = (focus_metrics(measured, offsets) for measured, _ in outputs)
    both = gq & gs
    # Aggregate only. The same ground experiment provided labels and uses these as position checks.
    return dict(reference_queries=len(targets), joint=int(both.sum()), vv=int(gq.sum()), vh=int(gs.sum()),
                vv_vh_peaks_both_within_40m=int((both & (np.linalg.norm(q, axis=1)<=40.) &
                                                   (np.linalg.norm(s, axis=1)<=40.)).sum()),
                vv_vh_peak_separation_within_40m=int((both & (np.linalg.norm(q-s, axis=1)<=40.)).sum()),
                median_relative_power_db=[float(np.round(np.median(x[both]), 8)) if both.any() else None
                                          for x in (dbq, dbs)],
                source_grd=asset["product"])


def tile_file(rc):
    index = {}
    for i, point in enumerate(rc):
        row, col = point//512*512
        index.setdefault(f"{row}_{col}.npz", []).append(i)
    return index


def run(project, data, archive):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = load("rd_native_spectral_filter/rd_filter.py")
    surface = load("west_ground_background_surface/study.py")
    truth = load("west_object_identity_factorization/inputs.py")
    packed = load("west_crowded_second_peak/deblend.py")
    torch.set_num_threads(2)
    networks = packed.models(r, project, data)
    lock = read(PUBLIC/"west_original_halfwindow_rerank/lock.json")
    cut = lock["anchors"]["high"]
    assert cut == -2.3752784729003906
    previous = read(PUBLIC/"west_ground_background_surface/lock.json")["training"]["train_by_date"]
    counts = {}
    for day in DAYS:
        directory = data/"dense_polar_channels"/day
        bank = r.engine.open_bank(data, project, day, "train")
        old = bank.calls
        held = r.engine.original(data, day, "full")
        check = old[::251]
        reproduced = measure_day(check[:, 1:].astype(int), directory, tile_file, r, packed, networks)
        err = np.max(abs(reproduced-check[:, 0]))
        assert err < 2e-5
        picks, roles, _ = r.engine.labelled(data, project, day, old)
        old_nonships = old[picks[roles == 1]]
        feature_old, _ = surface.extract(r, data, day, old_nonships, "train")
        old_nonships = old_nonships[np.isfinite(feature_old).all(1)]
        assert len(old_nonships) == previous[day]["explicit_nonship"]
        grid, events, reference_role, admitted = truth.product_truth(data, project, day)
        ref_tree = cKDTree(events)
        dist, ids = ref_tree.query(grid(*old_nonships[:, 1:].T), k=2)
        assert ((dist[:, 0] <= PAIR_RADIUS) & (dist[:, 1] > PAIR_RADIUS)).all()
        assert all(admitted[ids[:, 0]] & (reference_role[ids[:, 0]] == 1))
        rc, targets, _, detail = short_grid(truth, grid, events, reference_role, admitted)
        visible = visible_cells(rc, directory, tile_file, r, day, truth)
        rc, targets = rc[visible], targets[visible]
        assert len(np.unique(rc, axis=0)) == len(rc)
        assert not set(map(tuple, rc)) & set(map(tuple, held[:, 1:]))
        measured = measure_day(rc, directory, tile_file, r, packed, networks)
        cells = np.column_stack((measured, rc))
        obs, _ = surface.extract(r, data, day, cells, "train")
        usable = np.isfinite(obs).all(1)
        already = np.isin(targets, ids[:, 0])
        old_coordinates = set(map(tuple, old[:, 1:].astype(int)))
        is_old_grid = np.asarray([tuple(p) in old_coordinates for p in rc], dtype=bool)
        for p, score in zip(rc[is_old_grid], measured[is_old_grid], strict=True):
            [idx] = np.flatnonzero((old[:, 1:] == p).all(1))
            assert abs(score-old[idx, 0]) < 2e-5
        raw_margin = measured-cut
        focus_targets = np.unique(targets[usable & (abs(raw_margin) <= 1.) & ~is_old_grid])
        detail.update(observed_cells=len(rc), supported_cells=int(usable.sum()),
                      supported_references=len(np.unique(targets[usable])), archived_fit_negatives=len(ids),
                      max_abs_detector_replay_difference=float(err),
                      band_accounting_new_cells=support_counts(targets, raw_margin, already, usable & ~is_old_grid),
                      band_accounting_existing_cells=support_counts(targets, raw_margin, already, usable & is_old_grid),
                      focused_checks=focused(archive, day, grid, truth.utm, focus_targets, events))
        counts[day] = detail
        print(day, detail, flush=True)
    return dict(early=counts, original_high=cut, range_m=RADIUS, competitor_radius_m=PAIR_RADIUS,
                older_centres_reread=True, trained=False, late_reference_read=False,
                formal_engineering_scored=False,
                protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "data", "archive"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    path = HERE/FILES[0]
    assert path.exists() == args.verify
    out = run(args.project, args.data, args.archive)
    raw = (json.dumps(out, indent=2, allow_nan=False)+"\n").encode("utf8")
    if args.verify:
        assert raw == path.read_bytes()
        report = dict(independent_byte_match=True, intake_sha256=sha256(raw).hexdigest(),
                      formal_engineering_scored=False)
        (HERE/"verification.json").write_bytes((json.dumps(report, indent=2)+"\n").encode("utf8"))
    else:
        path.write_bytes(raw)


if __name__ == "__main__":
    main()

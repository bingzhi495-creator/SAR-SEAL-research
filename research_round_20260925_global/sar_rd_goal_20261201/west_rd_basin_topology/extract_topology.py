"""Read detector topology under the canonical frozen detector, in ordinary streamed tiles."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import stat
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from topology import BRANCHES, DISK, FEATURES, RADIUS_CELLS, SIDE, read

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "within_scene_context"), str(PUBLIC / "dense_polar_channels")]
from context import EARLY, LATE, bank, get

SEEDS = (271, 619)
GRID_BLOCK = 512
EXTRACTION_CHUNK = 384


def ordinary(path):
    for entry in (path, *path.parents):
        data = entry.lstat()
        if (entry.name.casefold() == "private" or entry.is_symlink()
                or getattr(data, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Unapproved nonordinary path: {entry}")
    return path


def tile_name(top, left):
    return f"{top}_{left}.npz"


def known_calls(data, day, scope):
    if scope == "train":
        ordinary(data / "peak_aligned_identity" / f"{day}_blind.npz")
    elif scope in ("cal", "full"):
        ordinary(data / "dual_source_control" / f"{day}_calls.npz")
    elif scope == "sub":
        ordinary(data / "paired_rd_external_water" / f"{day}_calls.npz")
    values = bank(data, day, scope)
    assert values.ndim == 2 and values.shape[1] == 3 and np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, 1:], values[:, 1:].astype(int))
    return values


def plan(data, day, scopes):
    root = data / "dense_polar_channels" / day
    registered = get(ordinary(root / "grid.json"))
    calls = {scope: known_calls(data, day, scope) for scope in scopes}
    tiles = defaultdict(lambda: defaultdict(list))
    for scope in calls:
        for i, (_, y, x) in enumerate(calls[scope]):
            tile = (int(y)//GRID_BLOCK*GRID_BLOCK, int(x)//GRID_BLOCK*GRID_BLOCK)
            tiles[tile][scope].append(i)
    paths = {key: ordinary(root / tile_name(*key)) for key in tiles}
    assert set(path.name for path in paths.values()) <= set(registered["files"])
    return calls, tiles, paths


def tiles_payload(paths):
    total = 0
    for path in paths:
        with ZipFile(path) as tile:
            total += sum(tile.getinfo(key + ".npy").compress_size
                         for key in ("vh", "vv", "domain", "core", "offset"))
    return total


def make_models(data):
    import torch
    from torch import nn
    from train_scan import CenterModel

    if not torch.cuda.is_available():
        raise RuntimeError("Canonical center replay requires the existing CUDA runtime")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    trained = data / "dense_polar_channels"
    models = []
    for seed in SEEDS:
        model = CenterModel()
        conv = model.net[0]
        model.net[0] = nn.Conv2d(2, conv.out_channels, conv.kernel_size,
                                 padding=conv.padding, dilation=conv.dilation)
        model.load_state_dict(torch.load(ordinary(trained / f"aligned_{seed}.pt"),
                                         map_location="cpu", weights_only=True))
        models.append(model.cuda().eval())
    return torch, models


def fields(tile, top, left, day, partial, torch, models):
    sr, sc, h, w = map(int, tile["core"])
    np.testing.assert_array_equal(np.asarray(tile["offset"]) + [sr, sc], [top, left])
    core = np.s_[sr:sr+h, sc:sc+w]
    with torch.inference_mode():
        x = torch.cat([torch.from_numpy(tile[k][None, None]).cuda() for k in ("vh", "vv")], dim=1)
        heat = torch.stack([model(x) for model in models]).mean(0)[0, 0].cpu().numpy()[core]
    valid = tile["domain"][core].copy()
    if day in EARLY:
        r, c = np.ogrid[:h, :w]
        valid &= (r >= 32) & (r < 480) & (c >= 32) & (c < 480)
    if partial is not None:
        assert partial.shape == valid.shape and not np.any(partial & ~valid)
    return heat, valid


def crops(heat, valid, x, y):
    """Restrict to canonical owner-core pixels, including exact original invalid support."""
    radius = RADIUS_CELLS
    y_window, x_window = y[:, None] + np.arange(-radius, radius+1), x[:, None] + np.arange(-radius, radius+1)
    y_known = (y_window >= 0) & (y_window < heat.shape[0])
    x_known = (x_window >= 0) & (x_window < heat.shape[1])
    yy = np.clip(y_window, 0, heat.shape[0]-1)[:, :, None]
    xx = np.clip(x_window, 0, heat.shape[1]-1)[:, None, :]
    support = valid[yy, xx] & y_known[:, :, None] & x_known[:, None, :] & DISK
    return np.where(support, heat[yy, xx], np.nan)


def store_atomic(dst, fields):
    staged = dst.with_suffix(".npz.part")
    with staged.open("xb") as sink:
        np.savez_compressed(sink, **fields)
    with np.load(staged, allow_pickle=False) as restored:
        for key, expected in fields.items():
            np.testing.assert_array_equal(restored[key], expected)
    staged.replace(dst)


def run_day(data, day, prepared, torch, models):
    t0 = perf_counter()
    calls, tiles, paths = prepared
    by_scope = {scope: dict(calls=orig, ready=np.zeros(len(orig), dtype=bool),
                            coverage=np.full(len(orig), np.nan, dtype=np.float32),
                            values=np.full((len(orig), len(BRANCHES), len(FEATURES)), np.nan, dtype=np.float32))
                for scope, orig in calls.items()}
    check = {key: dict(centers=0, max_center_delta=0., exact_ring_checks=0, input_cores=0) for key in calls}
    sub = {}
    if "sub" in calls:
        source = ordinary(data / "multidate_dense_control" / f"{day}_domain.npz")
        with np.load(source, allow_pickle=False) as z:
            sub = {tuple(map(int, key.split("_"))): z[key] for key in z.files if tuple(map(int, key.split("_"))) in tiles}
    for own, queries in sorted(tiles.items()):
        top, left = own
        if day in EARLY:
            from train_scan import split
            assert set(queries) == {split(day, top, left)}
        with np.load(paths[own], allow_pickle=False) as pack:
            heat, valid = fields(pack, top, left, day, sub.get(own), torch, models)
        for scope, unknown in queries.items():
            actual = sub[own] if scope == "sub" else valid
            indices = np.asarray(unknown)
            rows, cols = calls[scope][indices, 1:].astype(int).T
            y, x = rows-top, cols-left
            assert actual[y, x].all()
            delta = float(np.max(np.abs(heat[y, x] - calls[scope][indices, 0])))
            assert delta <= 1e-5, (day, scope, delta)
            entry = check[scope]
            entry["centers"] += len(indices)
            entry["max_center_delta"] = max(entry["max_center_delta"], delta)
            entry["input_cores"] += 1
            for start in range(0, len(indices), EXTRACTION_CHUNK):
                sl = slice(start, start+EXTRACTION_CHUNK)
                windows = crops(heat, actual, x[sl], y[sl])
                np.testing.assert_array_equal(windows[:, RADIUS_CELLS, RADIUS_CELLS], heat[y[sl], x[sl]])
                result = read(windows, np.column_stack((rows[sl], cols[sl])), day)
                entry["exact_ring_checks"] += result.pop("controls_verified")
                for key, values in result.items():
                    by_scope[scope][key][indices[sl]] = values

    out = data / HERE.name
    out.mkdir(exist_ok=True)
    for scope, fields_in in by_scope.items():
        report = check[scope]
        assert report["centers"] == len(fields_in["calls"])
        assert np.isfinite(fields_in["coverage"]).all()
        report["candidate_count"] = len(fields_in["calls"])
        report["ready"] = int(fields_in["ready"].sum())
        report["coverage_q10_q50_q90"] = np.quantile(fields_in["coverage"], [.1, .5, .9]).tolist()
        report["nonidentical_true_to_null"] = {
            arm: int(np.any(fields_in["values"][fields_in["ready"], 0] !=
                            fields_in["values"][fields_in["ready"], i], axis=1).sum())
            for i, arm in enumerate(BRANCHES) if i
        }
        store_atomic(out / f"{day}_{scope}_topology.npz", fields_in)
    answer = dict(day=day, scope=check, branches=BRANCHES, features=FEATURES, topology_crop_cells=SIDE,
                  core_only=True, source_tile_member_bytes=tiles_payload(paths.values()),
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  elapsed_seconds=perf_counter()-t0, reference_labels_read=False,
                  candidate_level_cache_only=True, raw_heatmaps_written=False)
    (HERE / f"admission_{day}.json").write_text(json.dumps(answer, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(day, json.dumps(answer, allow_nan=False), flush=True)


def run(data, days, max_input_mib, include_july19_train=False):
    data = data.absolute()
    prepared = {}
    for day in days:
        if day == EARLY[0] and not include_july19_train:
            scopes = ("cal",)
        else:
            scopes = ("train", "cal") if day in EARLY else ("full", "sub")
        prepared[day] = plan(data, day, scopes)
    declared = sum(tiles_payload(paths.values()) for _, _, paths in prepared.values())
    if declared > max_input_mib * (1 << 20):
        raise ValueError(f"Ordinary tile plan exceeds the permitted byte cap: {declared} bytes")
    print(f"Frozen detector tile plan {declared} bytes, work chunk {EXTRACTION_CHUNK} candidates", flush=True)
    torch, models = make_models(data)
    for day in days:
        run_day(data, day, prepared[day], torch, models)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("days", nargs="+", choices=(*EARLY, *LATE))
    cli.add_argument("--max-input-mib", type=int, default=640)
    cli.add_argument("--include-july19-train", action="store_true")
    args = cli.parse_args()
    run(args.data, args.days, args.max_input_mib, args.include_july19_train)

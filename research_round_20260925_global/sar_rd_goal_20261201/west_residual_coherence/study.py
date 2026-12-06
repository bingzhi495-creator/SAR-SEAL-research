"""Audit spring seasonal coherence at the exact strong West residual operating point."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
import requests
from urllib3.exceptions import HTTPError as TransportError

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
FACILITY = PUBLIC / "west_residual_reference_subtypes"
FILES = ("lock.json", "results.json")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
RULES = ("local_coh12", "long_coh")
ARMS = ("history", *(arm for rule in RULES for arm in (rule, rule+"_east")))
OFFSETS = np.array([[0., 0.], [1000., 0.]])
NEIGHBOR = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)])
CENTER = 4
NEIGHBOR_INDEX = np.arange(9) != CENTER
BUDGET = 32 << 20


def read(path):
    return json.loads(path.read_bytes())


def load_samples(tile, metric, nbytes, sampler):
    url = sampler.metric_url(tile, metric)
    with requests.Session() as session:
        session.trust_env = False
        chunks, etag = [], None
        for start in range(0, nbytes, 1 << 18):
            finish = min(nbytes, start + (1 << 18)) - 1
            headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{finish}"}
            expected = finish - start + 1
            for attempt in range(3):
                try:
                    with session.get(url, headers=headers, stream=True, timeout=(8, 16)) as response:
                        if response.status_code >= 500:
                            response.raise_for_status()
                        if (response.status_code != 206
                                or int(response.headers["Content-Length"]) != expected
                                or response.headers.get("Content-Range") != f"bytes {start}-{finish}/{nbytes}"):
                            raise ValueError("Public coherence file changed after preflight")
                        revision = response.headers.get("ETag")
                        if not revision or (etag is not None and revision != etag):
                            raise ValueError("Public coherence object revision changed")
                        body = response.raw.read(expected)
                    if len(body) != expected:
                        raise OSError("Public coherence range truncated")
                    chunks.append(body)
                    etag = revision
                    break
                except (requests.exceptions.RequestException, TransportError, OSError, TimeoutError):
                    if attempt == 2:
                        raise
        raw = b"".join(chunks)
    if len(raw) != nbytes:
        raise ValueError("Public coherence file truncated")
    with Image.open(BytesIO(raw)) as image:
        grid = np.asarray(image)
        scale = image.tag_v2.get(33550)
        tie = image.tag_v2.get(33922)
    north, west = sampler.grid_from_tile(tile)
    scale_expected = 1 / sampler.NATIVE_GRID_SIZE
    if (grid.shape != (sampler.NATIVE_GRID_SIZE,) * 2 or grid.dtype != np.uint8 or grid.max() > 100
            or not np.allclose(scale[:2], (scale_expected,) * 2)
            or tie[:5] != (0., 0., 0., west, north)):
        raise ValueError("Unexpected ASF coherence data source encoding or geometry")
    return grid, sha256(raw).hexdigest()


class Atlas:
    def __init__(self, sampler):
        self.sampler = sampler
        self.grids = {}
        self.receipts = {}
        self.bytes = 0

    def coordinates(self, xy, zone):
        latlon = self.sampler.inverse_utm((xy[:, None, :] + OFFSETS).reshape(-1, 2), zone)
        scale = self.sampler.NATIVE_GRID_SIZE
        # Use pixel centers for neighbors to preserve exact native-pixel adjacency
        # even when the target lies on a one-degree tile edge.
        scaled_lat = latlon[:, 0] * scale
        north_owner = np.ceil(scaled_lat).astype(np.int64) - 1
        east_owner = np.floor(latlon[:, 1] * scale).astype(np.int64)
        native_center = np.column_stack((north_owner + 0.5, east_owner + 0.5)) / scale
        directions = np.array([-1, 1]) * NEIGHBOR / scale
        positions = native_center[:, None, :] + directions
        tile, row, column = self.sampler.pixel_indexes(positions.reshape(-1, 2))
        return tile.reshape(-1, 9), row.reshape(-1, 9), column.reshape(-1, 9)

    def prepare(self, sources):
        new = sorted(set(sources) - self.receipts.keys())
        with ThreadPoolExecutor(max_workers=6) as executor:
            plan = dict(zip(new, executor.map(self.sampler.metadata, new), strict=True))
            pending = sum(size for _, size in plan.values())
            if self.bytes + pending > BUDGET or any(
                    size > self.sampler.MAX_TILE_BYTES for _, size in plan.values()):
                raise ValueError("Spring coherence input exceeds registered network budget")
            tasks = {key: executor.submit(load_samples, *key, size, self.sampler)
                     for key, (status, size) in plan.items() if status == 200}
            for (tile, metric), (status, size) in plan.items():
                grid, digest = tasks[tile, metric].result() if status == 200 else (None, None)
                self.grids[tile, metric] = grid
                self.receipts[tile, metric] = dict(status=status, payload_bytes=size, sha256=digest)
            self.bytes += pending

    def sample(self, xy, zone):
        tiles, rows, cols = self.coordinates(xy, zone)
        metrics = self.sampler.CORE_METRICS
        neighbors = set(tiles.ravel())
        centers = set(tiles[:, CENTER])
        self.prepare([(tile, metrics[0]) for tile in neighbors]
                     + [(tile, kind) for kind in metrics[1:] for tile in centers])
        levels = np.zeros(tiles.shape, dtype=np.uint8)
        long = np.zeros((len(tiles), len(metrics)), dtype=np.uint8)
        for tile in sorted(neighbors):
            matrix = self.grids[tile, metrics[0]]
            if matrix is not None:
                query = tiles == tile
                levels[query] = matrix[rows[query], cols[query]]
        long[:, 0] = levels[:, CENTER]
        for tile in sorted(centers):
            query = tiles[:, CENTER] == tile
            for i, metric in enumerate(metrics[1:], 1):
                matrix = self.grids[tile, metric]
                if matrix is not None:
                    long[query, i] = matrix[rows[query, CENTER], cols[query, CENTER]]
        return levels.reshape(len(xy), 2, 9), long.reshape(len(xy), 2, len(metrics))

    def receipt(self):
        return dict(archive_objects={f"{t}/{m}": item for (t, m), item in sorted(self.receipts.items())},
                    accepted_public_payload_bytes=self.bytes, cap_bytes=BUDGET)


def classify(levels, curve, east_observed):
    local_mid = levels[:, :, CENTER]
    local_near = np.median(levels[:, :, NEIGHBOR_INDEX], axis=2)
    long_mid = np.median(curve[:, :, 1:], axis=2)
    source = dict(local_coh12=(levels > 0).all(axis=2), long_coh=(curve > 0).all(axis=2))
    stable = dict(local_coh12=(local_mid >= 10) & (local_mid - local_near >= 2),
                  long_coh=(long_mid >= 45) & (long_mid * 10 >= curve[:, :, 0] * 9.0))
    support = {name: valid.all(axis=1) & east_observed for name, valid in source.items()}
    flags = {}
    for name, votes in stable.items():
        flags[name] = support[name] & votes[:, 0]
        flags[name+"_east"] = support[name] & votes[:, 1]
    return source, support, flags


def roles(marks):
    total = Counter(role for _, role, _, _ in marks)
    return {name: total[name] for name in ROLES}


def count_status(marks, flags):
    return roles([row for row in marks if flags[row[3]]])


def compare(baseline, revised):
    ids = lambda rows: {i for _, p, i, _ in rows if p == "tp"}
    orig, now = ids(baseline), ids(revised)
    return dict(lost=len(orig-now), gained=len(now-orig))


def run(project, data, output, *, downstream=None):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(HISTORY / "study.py"))
    historic_src = runpy.run_path(str(history["CATALOGUE"]))
    historic = historic_src["catalogue"](project.resolve())
    prox = runpy.run_path(str(FACILITY / "facility.py"))
    inherited = {}
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()

    def observer(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        previous = read(FACILITY / ("facility_lock.json" if early else "facility_results.json"))
        if not inherited:
            inherited["catalog"] = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            inherited["catalog"]["catalogue"].__globals__["get"] = prox["read_json"]
            inherited["geometry"] = runpy.run_path(str(PUBLIC / "west_grd_novelty/source_candidates.py"))["candidates"]
            sys.path.insert(0, str(PUBLIC / "west_coherence_decay"))
            import sampling
            inherited["atlas"] = Atlas(sampling)
        cut = cuts["stacked"]
        branches, scope = {method: {} for method in ARMS}, {}
        extension_frames = []
        for day, (graph, scores, rejected) in frames.items():
            calls = scores["stacked"]
            if not all(graph.order[tuple(row[1:])] == i for i, row in enumerate(calls)):
                raise ValueError("Strong score and reference graph order differ")
            gates, _ = history["history_masks"](historic[0], historic[2], {"real": historic[1]}, graph.positions)
            kept = (calls[:, 0] >= cut) & ~rejected["either"] & ~gates["real"][1]
            ids = np.flatnonzero(kept)
            facilities, point_count = prox["measure_sites"](inherited["catalog"], r, project, data, day, calls[ids])
            baseline = graph.mark(calls[ids])
            near = np.zeros(len(calls), dtype=bool)
            near[ids] = facilities["site50"]
            earlier = previous["by_day"][day]
            assert point_count == earlier["active_margin90_facilities"]
            assert count_status(baseline, near) == earlier["residual"]["site50"]
            _, zone, origin = inherited["geometry"](data, project, day, "full")
            xy = origin + 20 * (calls[ids, 1:][:, ::-1] + .5) * [1., -1.]
            domain = inherited["catalog"]["Support"](data, day, origin)
            peer_inside = domain.contains(domain.cells(xy + OFFSETS[1]), "full")
            levels, curve = inherited["atlas"].sample(xy, zone)
            source, shared, reject = classify(levels, curve, peer_inside)
            if downstream is not None:
                extension_frames.append((day, graph, calls, kept, ids, curve, peer_inside, reject))


            def full(mask):
                grid_mask = np.zeros(len(calls), dtype=bool)
                grid_mask[ids] = mask
                return grid_mask

            branches["history"][day] = baseline
            for name, mask in reject.items():
                branches[name][day] = graph.mark(calls[kept & ~full(mask)])
            facts = dict(east_in_same_searched_domain=peer_inside,
                         **{name+"_real_complete": mask[:, 0] for name, mask in source.items()},
                         **{name+"_east_complete": mask[:, 1] for name, mask in source.items()},
                         **{name+"_shared": mask for name, mask in shared.items()},
                         **{name+"_removed": mask for name, mask in reject.items()})
            scope[day] = {}
            for region, spatial_mask in (("all", kept), ("site50", near), ("outside50", kept & ~near)):
                scope[day][region] = dict(total=count_status(baseline, spatial_mask),
                    stages={name: count_status(baseline, spatial_mask & full(value))
                            for name, value in facts.items()})
            print(phase, day, len(ids), {k: int(v.sum()) for k, v in shared.items()},
                  {k: int(v.sum()) for k, v in reject.items()}, flush=True)
        points = {name: r.engine.earlier_score.snapshot(r.engine.rank_inputs(rows), cut, n, area)
                  for name, rows in branches.items()}
        assert points["history"] == previous["points"]["history"]
        identity = {name: {day: compare(branches["history"][day], rows) for day, rows in days.items()}
                    for name, days in branches.items()}
        lock = output / "lock.json"
        if early:
            eligible = [name for name in RULES if points[name]["fp"] < points["history"]["fp"]
                        and not any(day["lost"] for day in identity[name].values())]
            chosen = min(eligible, key=lambda name: (points[name]["fp"],
                         points[name]["breakdown"].get("explicit_nonship", 0), RULES.index(name)),
                         default="history")
            previous_lock = {}
        else:
            assert lock.is_file()
            chosen = read(lock)["chosen"]
            previous_lock = dict(july_lock_sha256=sha256(lock.read_bytes()).hexdigest())
        target = lock if early else output / "results.json"
        receipt = dict(chosen=chosen, points=points, identities=identity, by_day=scope,
                       atlas=inherited["atlas"].receipt(), protocol_sha256=protocol,
                       scope_area_km2=area, scope_reference_ships=n, no_training=True,
                       late_reference_read_before_lock=False, positions_persisted=False,
                       formal_confirmation_scored=False, **previous_lock)
        r.engine.save(target, receipt)
        if downstream is not None:
            downstream(phase, r, extension_frames, cut, n, area, receipt)

        print(phase, chosen, {k: (v["tp"], v["fp"]) for k, v in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_residual_coh_upstream_", dir=data) as scratch:
        upstream = Path(scratch)
        stack["run"](project, data, upstream, observer=observer)
        for name in FILES:
            assert (upstream / name).read_bytes() == (STACK / name).read_bytes(), name


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise FileExistsError("Check whether prior receipts exist before execution")
    started = perf_counter()
    with TemporaryDirectory(prefix="west_residual_coherence_", dir=args.data) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        digests = {name: sha256((output / name).read_bytes()).hexdigest() for name in FILES}
        if args.verify:
            assert all((output / name).read_bytes() == (HERE / name).read_bytes() for name in FILES)
        else:
            for name in FILES:
                (output / name).replace(HERE / name)
    elapsed = round(perf_counter() - started, 3)
    receipt = dict(elapsed_seconds=elapsed, contents_sha256=digests,
                   independent_byte_replay=args.verify, formal_confirmation_scored=False)
    name = "verification.json" if args.verify else "runtime.json"
    (HERE / name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Finished after {elapsed} s", flush=True)


if __name__ == "__main__":
    main()

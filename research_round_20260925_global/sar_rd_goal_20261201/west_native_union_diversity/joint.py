"""Additional diagnostic with ground-block diversity shared across distance bands."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
main = SimpleNamespace(**runpy.run_path(str(HERE / "diversity.py")))
native = main.native
MODES = ("joint_rank", "joint_ground_blocks", "joint_permuted_blocks")


def choose(pools, mode, origin, day):
    sources = [pools[band]["union"] for band in native.BANDS]
    all_rows = np.vstack(sources)
    assignments = np.repeat(np.arange(len(sources)), [len(rows) for rows in sources])
    indexes = np.lexsort((all_rows[:, 2], all_rows[:, 1], -all_rows[:, 0]))
    rows, layers = all_rows[indexes], assignments[indexes]
    xy = origin + 20. * np.column_stack((rows[:, 2] + .5, -rows[:, 1] - .5))
    real_blocks = np.floor(xy / (20. * main.BLOCK_CELLS)).astype(int)
    blocks = real_blocks.copy()
    if mode == "joint_permuted_blocks":
        rng = np.random.default_rng(np.random.SeedSequence([main.SEED, int(day), 193]))
        for band_number in range(len(sources)):
            take = np.flatnonzero(layers == band_number)
            blocks[take] = blocks[rng.permutation(take)]

    picked, visited_blocks = [], set()
    budget = np.zeros(len(sources), int)
    passes = (True, False) if mode != "joint_rank" else (False,)
    for prioritize_blocks in passes:
        for i, (layer, block) in enumerate(zip(layers, map(tuple, blocks), strict=True)):
            if budget[layer] == main.MOST or i in picked:
                continue
            if prioritize_blocks and block in visited_blocks:
                continue
            if any(np.linalg.norm(rows[i, 1:] - rows[j, 1:]) <= 6. for j in picked):
                continue
            picked.append(i)
            visited_blocks.add(block)
            budget[layer] += 1
            if (budget == main.MOST).all():
                return rows[picked], {
                    band: int(budget[i]) for i, band in enumerate(native.BANDS)
                }
    raise ValueError("The shared-spacing control did not assemble the exact pair of 12-query budgets")


def evaluate(r, data, project, day, frame, lock):
    original, _, measured, origin, _ = frame
    high = original[original[:, 0] >= r.CUT]
    pools = main.choose_pools(measured, lock["scales"])
    union = np.vstack([pools[band]["union"] for band in native.BANDS])
    all_rows = np.vstack((original, union))
    _, ids = np.unique(all_rows[:, 1:], axis=0, return_index=True)
    truth = r.engine.audit.references(project, data, day, origin)["full"]
    graph = r.engine.scene_for(all_rows[ids], truth, origin)
    old_hits = {m[2] for m in graph.mark(original) if m[1] == "tp"}
    old_potential = graph.potential(graph.order[tuple(row[1:])] for row in original)
    state = graph, high, graph.mark(high), graph.ship_ids - old_hits, graph.ship_ids - old_potential
    output = {}
    for mode in MODES:
        selected, budget = choose(pools, mode, origin, day)
        output[mode] = dict(**main.identities(selected, state), **main.counts(selected, origin),
                            by_layer_query_count=budget)
    return output


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / d) for d in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(main.PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    lock = json.loads((HERE / "lock.json").read_bytes())
    geometry = {}
    early = native.prepare(r, project, data, native.DAYS[0])
    pools = main.choose_pools(early[2], lock["scales"])
    for mode in MODES:
        selected, budget = choose(pools, mode, early[3], native.DAYS[0])
        geometry[mode] = dict(**main.counts(selected, early[3]), by_layer_query_count=budget)
    code_hash = sha256((HERE / "JOINT_PROTOCOL_ZH.md").read_bytes()).hexdigest()
    late = {d: evaluate(r, data, project, d, native.prepare(r, project, data, d), lock) for d in native.DAYS[1:]}
    out_id = main.emit(HERE / "joint.json", dict(early_geometry=geometry, by_day=late,
                       primary_lock_sha256=sha256((HERE / "lock.json").read_bytes()).hexdigest(),
                       joint_scope_sha256=code_hash, retrospective_followup=True,
                       formal_confirmation_scored=False), verify)
    if verify:
        receipt_path = HERE / "verification.json"
        receipt = json.loads(receipt_path.read_bytes())
        receipt["byte_exact"]["joint.json"] = out_id
        main.emit(receipt_path, receipt, False)
    print(out_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.project, args.data, args.verify)

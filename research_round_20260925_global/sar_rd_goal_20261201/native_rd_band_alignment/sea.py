"""Replay within-chart local transfer on the established July calibration and August/September development seas."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

from alignment import ARMS, HERE

spec = importlib.util.spec_from_file_location("native_band_sea_replay", HERE.parent / "native_rd_candidate_band/evaluate.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def read_scores(data, day, scope):
    columns = data / "native_rd_candidate_band" / f"{day}_{scope}_columns.npz"
    with np.load(columns) as stored:
        source, col = stored["source"], stored["col"]
    with np.load(data / "native_rd_chart_rerank/derived" / f"{day}_{scope}_scores.npz") as stored:
        base = stored["base"]
    good = source >= 0
    owner = source[good]
    selected_band = replay.left_edge(col[good], 4)
    rng = np.random.default_rng(int(day) + 14531)
    shuffled = np.arange(len(owner))
    for chart in np.unique(owner):
        positions = np.flatnonzero(owner == chart)
        shuffled[positions] = rng.permutation(positions)
    assert np.array_equal(owner, owner[shuffled])
    original = base[:, 0].astype("f8")
    scores = {"base": original}
    with np.load(data / HERE.name / f"{day}_scores.npz") as chart_scores:
        for arm in ARMS:
            table = chart_scores[arm]
            local = table[owner, selected_band] - table.mean(axis=1)[owner]
            assert np.isfinite(local).all()
            for key, adjustment in ((arm, local), (arm + "_shuffled", local[shuffled])):
                proposal_scores = original.copy()
                proposal_scores[good] += adjustment
                scores[key] = proposal_scores
    return base, source, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    replay.run_experiment(args.project, args.data, args.stage, HERE, read_scores, (("base", "base"),),
                          "paired", ("base", "wrong_chart", "paired_shuffled"))


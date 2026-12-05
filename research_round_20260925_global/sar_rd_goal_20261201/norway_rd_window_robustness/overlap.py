"""Count the shared ADC pulse support of the already frozen TOPS window guide."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from study import BASE, PUBLIC, read_base


METRICS = ("distinct_pulses", "sharing_consecutive_pairs", "max_disjoint_frames")


def support(positions):
    sorted_frames = np.sort(positions, axis=1)
    separation = np.diff(sorted_frames, axis=1)
    union_pulses = 128 + np.minimum(16 * separation, 128).sum(axis=1)
    shared_neighbors = (separation < 8).sum(axis=1)
    disjoint = np.ones(len(sorted_frames), dtype=int)
    last = sorted_frames[:, 0].copy()
    for current in sorted_frames[:, 1:].T:
        add = current - last >= 8
        last[add] = current[add]
        disjoint += add
    return dict(distinct_pulses=union_pulses, sharing_consecutive_pairs=shared_neighbors,
                max_disjoint_frames=disjoint)


def record(scope, counts):
    for name, values in support(scope).items():
        sample, frequency = np.unique(values, return_counts=True)
        counts[name].update({int(v): int(n) for v, n in zip(sample, frequency, strict=True)})


def inspect(project, data, output):
    base = read_base()
    base.primary.modules(project, data)
    sys.path[:0] = [str(base.GATE), str(project / "denmark_rd_blind_search")]
    from gate import guide, KEEP
    from maps import original
    from projector import geometry
    from spectra import LOCAL, old

    assert KEEP == 16
    sample = np.arange(16)[None, :]
    expected = ([368], [15], [2])
    for values, check in zip(support(sample).values(), expected, strict=True):
        np.testing.assert_array_equal(values, check)
    original_lock = base.read(BASE / "lock.json")
    prior = base.read(base.GATE / "lock.json")
    original_register = base.read(PUBLIC / "norway_rd_search" / "blind.json")
    types = ("all_16", "even_8")
    totals = {arm: {key: Counter() for key in METRICS} for arm in types}
    parts_checked = 0
    for group in base.primary.GROUPS:
        clock = base.read(LOCAL / f"clock_{group}.json")
        epoch, pri = np.asarray(clock["centres_s"]), clock["pri_s"]
        old_cache = old.CACHE / str(group)
        np.testing.assert_array_equal(epoch, base.read(old_cache / "clock.json")["centres_s"][2:-2])
        short = np.load(old_cache / "power.npy", mmap_mode="r", allow_pickle=False)
        centers, raw_guide = guide(short[2:-2], epoch, 1 / pri)
        for key in ("slope_hz_s", "midpoint_alias_hz"):
            np.testing.assert_allclose([m[key] for m in raw_guide],
                                       [m[key] for m in prior["rates"][str(group)]["empirical"]],
                                       rtol=0, atol=1e-9)
        official = original_lock["groups"][str(group)]
        assert base.primary.digest(centers.astype("<f8").tobytes()) == official["hann64_guides_sha256"]
        packet = base.read(old_cache / "headers.json")["attributes"]["metadata"]
        _, orbit = original.orbit()
        parts = base.primary.ground_parts(group, old, original, packet, epoch, orbit, geometry, original_register)
        spectral_width = np.load(LOCAL / f"p128_{group}.npy", mmap_mode="r", allow_pickle=False).shape[2]
        for name, part in parts.items():
            if not part["core"].any():
                continue
            frequency = part["freq"]
            r = part["rangecol"]
            guide_half = (r.mean(axis=1) < spectral_width / 2).astype(int)
            indices = np.argsort(abs(frequency - centers[guide_half]), axis=1, kind="stable")[:, :KEEP]
            assert base.primary.digest(indices.astype("<i2").tobytes()) == official["geometry_parts"][name]["order_sha256"]
            core = np.tile(part["core"][part["valid"]], part["four_subpoints"][0])
            assert int(core.sum()) == 4 * int(part["core"].sum())
            selected = indices[core]
            for arm, positions in zip(types, (selected, selected[:, ::2]), strict=True):
                record(positions, totals[arm])
            parts_checked += 1
    count = sum(totals["all_16"]["distinct_pulses"].values())
    assert count > 0
    assert all(count == sum(row.values()) for arm in totals.values() for row in arm.values())
    base.save(output, dict(historical_geometry_parts_verified=parts_checked, core_ground_subpoints=count,
                           spectrum_frame_pulses=128, frame_stride_pulses=16,
                           window_support_histograms=totals, labels_loaded=False, raw_spectra_written=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    inspect(args.project, args.data, args.output)

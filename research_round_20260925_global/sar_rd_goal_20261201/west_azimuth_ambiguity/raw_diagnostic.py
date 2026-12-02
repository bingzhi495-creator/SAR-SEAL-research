"""Compare late azimuth and orthogonal parents on the ordinary pre-water-mask mosaics."""

import argparse
from collections import Counter
from math import fsum, log10
import json
from pathlib import Path
import sys

import numpy as np

from sample import HERE, PUBLIC, MIN_COMMON, audit, measure

sys.path[:0] = [str(PUBLIC), str(PUBLIC / "west_budget_recovery")]
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking
from replay import scene_for

BANDS = {"rd": 1, "focused": 2}
AXES = ("azimuth", "orthogonal")
EXPECTED = {"20200824": (207, 36, 157), "20200910": (581, 100, 474)}
CHILD = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])


class RawSampler:
    def __init__(self, array):
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.int16:
            raise ValueError("Expected the three-field original int16 10 m mosaic")
        self.array = array

    def read(self, centers, displacements, band):
        result_shape = (*centers.shape[:-1], len(displacements))
        cells = (centers[..., None, :] + displacements).reshape(-1, 2)
        height, width = np.array(self.array.shape[:2]) // 2
        inside = ((cells >= 0) & (cells < [height, width])).all(axis=1)
        candidates = np.flatnonzero(inside)
        values = np.zeros(len(cells), dtype=np.float64)
        observed = np.zeros(len(cells), dtype=bool)
        for start in range(0, len(candidates), 65536):
            indexes = candidates[start:start + 65536]
            r, c = (cells[indexes] * 2).T
            rows, cols = r[:, None] + CHILD[0], c[:, None] + CHILD[1]
            support = (self.array[rows, cols, 0] > 0).all(axis=1)
            observed[indexes] = support
            fields = self.array[rows[support], cols[support], BANDS[band]]
            # A different order of the same four quantized samples gives the same sum.
            power = np.power(10., np.sort(fields, axis=1).astype(np.float64) / 10.)
            values[indexes[support]] = 10. * np.log10(power.mean(axis=1))
        return values.reshape(result_shape), observed.reshape(result_shape)


def check_pooling(sampler, cells):
    points = cells[np.linspace(0, len(cells) - 1, 20, dtype=int)]
    for band, field in BANDS.items():
        values, masks = sampler.read(points, np.array([[0, 0]]), band)
        assert masks.all()
        expected = []
        for r, c in points * 2:
            block = sampler.array[r:r + 2, c:c + 2, field]
            assert block.shape == (2, 2)
            expected.append(10. * log10(fsum(10. ** (int(x) / 10.) for x in block.flat) / 4.))
        np.testing.assert_allclose(values[:, 0], expected, atol=2e-13, rtol=0.)
    return len(points) * len(BANDS)


def coverage(ready, counts, geometry, tight):
    sign = counts >= MIN_COMMON
    np.testing.assert_array_equal(ready, sign.any(axis=1))
    used = np.where(sign, counts, 0)
    return dict(geometry=int(geometry.sum()), common_any_sign=int(ready.sum()),
                matched_plus_disc=int(sign[:, 0].sum()), matched_minus_disc=int(sign[:, 1].sum()),
                common_both_signs=int(sign.all(axis=1).sum()), common_pixels_per_axis=int(used.sum()),
                guaranteed_owner_common=int((tight & ready).sum()))


def radiometry(calls, roles, ready, counts, values, positive, negative):
    px = np.where(counts >= MIN_COMMON, counts, 0).sum(axis=1)
    reconstructed = values[..., 1] * px[:, None]
    brighter = np.rint(reconstructed).astype(int)
    np.testing.assert_allclose(reconstructed, brighter, atol=5e-5, rtol=0.)
    assert np.all((brighter >= 0) & (brighter <= px[:, None]))

    def summarize(select):
        use = select & ready
        group = values[use, :, 0]
        over = brighter[use]
        return dict(candidates=int(select.sum()), paired_candidates=int(use.sum()),
                    common_pixels_per_axis=int(px[use].sum()),
                    brighter_than_candidate_cells=dict(zip(AXES, map(int, over.sum(axis=0)), strict=True)),
                    candidates_with_a_brighter_cell=dict(zip(AXES, map(int, (over > 0).sum(axis=0)), strict=True)),
                    candidates_with_top5_mean_above_candidate=dict(
                        zip(AXES, map(int, (group > 0).sum(axis=0)), strict=True)),
                    azimuth_top5_exceeds_orthogonal=int((group[:, 0] > group[:, 1]).sum()),
                    orthogonal_top5_exceeds_azimuth=int((group[:, 1] > group[:, 0]).sum()),
                    top5_ties=int((group[:, 0] == group[:, 1]).sum()),
                    median_azimuth_minus_orthogonal_db=float(np.median(group[:, 0] - group[:, 1])) if len(group) else None)

    margins = values[..., 0]
    fields = {"original_rd_score": calls[:, 0],
              "smaller_azimuth_parent": -margins[:, 0], "smaller_orthogonal_parent": -margins[:, 1],
              "smaller_azimuth_excess_over_control": margins[:, 1] - margins[:, 0],
              "fewer_azimuth_brighter_cells": -brighter[:, 0],
              "fewer_azimuth_brighter_cells_relative_to_control": brighter[:, 1] - brighter[:, 0]}
    return dict(overall=summarize(np.ones(len(roles), dtype=bool)),
                by_original_role={role: summarize(roles == role) for role in sorted(set(roles))},
                known_near_score_pair_ranks={name: ranking(v, positive, negative) for name, v in fields.items()})


def run(data, project):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    days = {}
    for day, expected in EXPECTED.items():
        with np.load(audit.ordinary(data / "paired_dense_teacher" / f"{day}_calls.npz"),
                     allow_pickle=False) as z:
            original = z["ordinary"]
        path = data / HERE.name / f"{day}_geometry.npz"
        with np.load(audit.ordinary(path), allow_pickle=False) as z:
            np.testing.assert_array_equal(z["full_calls"], original)
            at_cut = original[:, 0] >= audit.ORIG_CUT
            calls, geom, offset_en, guaranteed = (z[f"full_{k}"][at_cut] for k in
                                                    ("calls", "geom", "offset_en", "owner_guaranteed"))
        assert np.all(np.isfinite(offset_en[geom])) and np.all(~guaranteed | geom)
        source = data / "dense_later_replay" / day / "cells10.npy"
        sampler = RawSampler(np.load(audit.ordinary(source), mmap_mode="r", allow_pickle=False))
        pooling_checks = check_pooling(sampler, calls[:, 1:].astype(int))
        observed = {band: measure(calls, geom, offset_en, sampler, band) for band in BANDS}
        _, ready, count, along, across = observed["rd"]
        for a, b in zip(observed["rd"][1:], observed["focused"][1:], strict=True):
            np.testing.assert_array_equal(a, b)

        origin = audit.origin(data, day, original)
        events = audit.references(project, data, day, origin)["full"]
        scene = scene_for(calls, events, origin)
        positions = scene.positions
        mark, merged = mark_scene(events, [(float(row[0]), xy, 0) for row, xy in zip(calls, positions, strict=True)])
        own = scene.mark(calls)
        assert not merged and [(x[0], x[1]) for x in own] == mark
        roles = np.empty(len(calls), dtype="U16")
        for _, role, _, row in own:
            roles[row] = role
        frequencies = Counter(roles)
        assert (len(calls), frequencies["tp"], sum(frequencies[k] for k in
               ("explicit_nonship", "unmatched", "duplicate"))) == expected

        exclusive_rows, ship = exclusive(calls, events, origin)
        admissible = ready[exclusive_rows]
        p, n = group_pairs(calls[exclusive_rows, 0], ship, admissible, .15)
        p, n = exclusive_rows[p], exclusive_rows[n]
        assert len(np.unique(np.r_[p, n])) == 2 * len(p)

        days[day] = dict(original_alerts=len(calls), original_roles=dict(frequencies),
                         geometry_and_support=coverage(ready, count, geom, guaranteed),
                         single_axis_support=dict(azimuth=int(along.sum()), orthogonal=int(across.sum())),
                         exclusive_known_common=dict(ship=int((admissible & ship).sum()),
                                                     nonship=int((admissible & ~ship).sum())),
                         unique_near_score_pairs=len(p), independent_scalar_pooling_checks=pooling_checks,
                         bands={band: radiometry(calls, roles, ready, count, value[0], p, n)
                                for band, value in observed.items()})
    return dict(late_only=True, original_threshold=audit.ORIG_CUT, original_alerts=sum(x[0] for x in EXPECTED.values()),
                measured_data_before_water_mask_may_include_land=True,
                source_band_pooling="20 m dB = 10 log10(mean(10 ** (integer 10 m dB / 10))) over 4 measured pixels",
                parent_test="200 m discs, matched relative positions at the same sign of both axes, min 16 cells per sign",
                newly_fitted_parameters=0, new_thresholds_selected=False, formal_confirmation_scored=False,
                days=days)


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("data", type=Path)
    parse.add_argument("project", type=Path)
    parse.add_argument("--check", action="store_true")
    args = parse.parse_args()
    output = json.dumps(run(args.data, args.project), indent=2, allow_nan=False) + "\n"
    dest = HERE / "raw_diagnostic.json"
    if args.check:
        assert dest.read_text(encoding="utf8") == output
    else:
        dest.write_text(output, encoding="utf8")

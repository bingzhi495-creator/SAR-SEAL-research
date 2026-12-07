"""Check predated navigation positions using the current pure native RD gate."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_native_flank_spectral_specificity/specificity.py")))
PRIMARY = ("notice26", "notice27")
OTHER = ("platform_operator", "platform_ukho")
ARMS = ("proximity", "stationary", "protected", "shifted_control")
RADIUS = 50


def attach(positions, facilities, admitted, radius=RADIUS):
    admitted = np.asarray(admitted, dtype=bool)
    points = facilities[admitted]
    distance, i = cKDTree(points).query(positions)
    j = np.flatnonzero(distance <= radius)
    return j, np.stack((positions[j], points[i[j]]), axis=1)


def report(context, project, data, selected, chart, support_api, station, fine, reader, mask):
    file = context["filename"]
    core, rank = context["core"], context["rank"]
    reference = BASE.read(BASE.PARENT / file)["additional"]["scores"]["pooled64_ridge_longest"]
    base = {}
    altered = {a: {} for a in ARMS}
    diagnostics = {}
    notes = chart.projection()

    for day, (graph, rows, values) in context["retained"].items():
        rejected = (values[:, 0] > BASE.POOL_THRESHOLD) | (values[:, 1] > BASE.RIDGE_THRESHOLD)
        assert dict(Counter(core.role_array(graph, rows)[rejected])) == reference["by_day"][day]["withdrawn"]
        calls = rows[~rejected]
        base[day] = graph.mark(calls)
        assert core.identities(base[day]) == core.identities(context["marks"][day])
        roles = core.role_array(graph, calls)
        positions, _, _, zone = reader["ground_positions"](rank, project, data, day, calls[:, 1:].astype(int))
        if not len(calls):
            raise ValueError("Expected archived high recall alarms")
        origin = positions[0] - 20 * (calls[0, 1:][::-1] + .5) * [1., -1.]
        block = support_api.Support(data, day, origin)
        if not block.contains(block.cells(positions), "full").all():
            raise ValueError("Inherited alarm support changed")
        transform = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
        from_zone31 = Transformer.from_crs(32631, 32600 + zone, always_xy=True)
        facilities = {name: np.array(from_zone31.transform(*notes[name])) for name in (*PRIMARY, *OTHER)}
        source = support_api.SCENE_FILES.get(day, f"later_acquisitions/{day}/reference.json")
        product = support_api.read(project / source)["product"]
        forward = lambda xy: block.contains(block.cells(xy), "full")

        d = {}
        allow = {}
        for name, point in facilities.items():
            geo = chart.measure_geometry(point, origin, forward)
            d[name] = {}
            for radius in (50, 120):
                total, measured, admitted, _ = chart.groups_on_disk(geo, radius)
                close = np.linalg.norm(positions - point, axis=1) <= radius
                d[name][str(radius)] = dict(expected_grid_cells=total, measured_grid_cells=measured,
                    eligible=bool(admitted), neighbor_roles=dict(Counter(roles[close])))
                if radius == RADIUS:
                    allow[name] = admitted
        indexes, pairs = attach(positions, np.array([facilities[name] for name in PRIMARY]), [allow[m] for m in PRIMARY])
        widths, flags, separation = station.measure(rank, reader, mask, project, day, pairs, zone, transform,
                                                     product, analyze=fine.analyze, columns=6)
        static, _, shifted, protect = flags[:, :4].T
        gates = (np.ones(len(indexes), dtype=bool), static, static & ~protect, shifted & ~protect)
        by_arm = {}
        for arm, gate in zip(ARMS, gates, strict=True):
            drop = np.zeros(len(calls), dtype=bool)
            drop[indexes[gate]] = True
            altered[arm][day] = graph.mark(calls[~drop])
            first, after = core.identities(base[day]), core.identities(altered[arm][day])
            by_arm[arm] = dict(withdrawn=dict(Counter(roles[drop])), lost=len(first-after), gained=len(after-first))
        diagnostics[day] = dict(site_support=d, by_arm=by_arm, admitted=dict(Counter(roles[indexes])),
            measured=dict(Counter(roles[indexes[widths > 0]])),
            separated_by_at_least_one_slant_sample_in_half=int(np.sum((widths > 0) & (separation >= .5))))

    def summary(marks):
        return rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(marks), context["cut"],
                                                   context["count"], context["area"])

    baseline = summary(base)
    assert baseline == reference["point"]
    replay = {a: summary(arm) for a, arm in altered.items()}
    if file == "lock.json":
        keep = all(x["by_arm"]["protected"]["lost"] == x["by_arm"]["protected"]["gained"] == 0
                   for x in diagnostics.values())
        candidate = replay["protected"]
        selected.append("protected" if keep and candidate["fp"] < baseline["fp"] and
                        candidate["breakdown"].get("explicit_nonship", 0) <
                        baseline["breakdown"]["explicit_nonship"] else "baseline")
    assert len(selected) == 1
    return dict(baseline=baseline, selected=selected[0], frozen=replay.get(selected[0], baseline),
                fixed_replay=replay, diagnostics=diagnostics, formal_confirmation_scored=False)


def main():
    upstream = BASE.load(BASE.ANCESTOR)
    pooled, ridge, nested = (BASE.load(BASE.POOLED, "two_flank.py"), BASE.load(BASE.RIDGE),
                             BASE.load(BASE.NESTED, "nested_flank.py"))
    station = BASE.load(PUBLIC / "west_facility_current_native_rd")
    fine = BASE.load(PUBLIC / "west_facility_native_fine_residual", "fine.py")
    selection = []
    geometry = None
    original = upstream.run

    def measure(waves, *unused):
        short = nested.nested(waves, 64)
        return np.column_stack((pooled.spectrum_scores(short)[:, 2], ridge.measure(waves)[:, 0]))

    def wrapped_run(project, data, output):
        def capture(context):
            nonlocal geometry
            if geometry is None:
                # Two historical scripts import different modules named audit.
                # The native replay has already imported its module at this point.
                import sys
                with patch.dict(sys.modules):
                    sys.modules.pop("audit", None)
                    library = BASE.load(PUBLIC / "west_facility_conditional", "catalog.py")
                    chart = BASE.load(PUBLIC / "west_chart_nonship_linkage")
                    reader = BASE.load(station.SOURCE).reader()
                    mask = BASE.load(station.SAFE).parent_sample
                    geometry = (chart, library, station, fine, reader, mask)
            return report(context, project, data, selection, *geometry)
        with patch.dict(original.__globals__, dict(HERE=HERE, ARMS=("pooled64", "longest_ridge"),
                ACTIVE_ARMS=(), EXTRA_REPORT=capture, measure=measure, MATCHED=(), LIMITS=())):
            original(project, data, output)

    with patch.dict(upstream.main.__globals__, dict(HERE=HERE, run=wrapped_run)):
        upstream.main()


if __name__ == "__main__":
    main()

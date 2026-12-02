"""Bound localized review using observed Newark short-aperture candidate routes."""

import importlib.util
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry.polygon import orient
from shapely.ops import transform


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("23", "28")
ARMS = ("original", "long_slant_range", "long_iso_range")
RADII = (120, 240)
FRACTIONS = (.05, .10, .20, .40)
CIRCLE_SEGMENTS_PER_QUADRANT = 32


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def complete_prefixes(sorted_scores):
    scores = np.asarray(sorted_scores)
    assert np.all(scores[:-1] >= scores[1:])
    if not len(scores):
        return np.array([0])
    return np.r_[0, np.flatnonzero(scores[:-1] != scores[1:])+1, len(scores)]


class Route:
    def __init__(self, centers, radius, domain, area_of):
        self.disks = shapely.buffer(shapely.points(centers), radius,
                                   quad_segs=CIRCLE_SEGMENTS_PER_QUADRANT)
        self.domain = domain
        self.area_of = area_of
        self.areas = {0: 0.}

    def geometry(self, count):
        return shapely.intersection(shapely.union_all(self.disks[:count]), self.domain)

    def area(self, count):
        if count not in self.areas:
            self.areas[count] = self.area_of(self.geometry(count))
        return self.areas[count]

    def fixed_budget(self, limit, prefixes):
        # Retaining more disks can only increase the area of their union.
        lo, hi = 0, len(prefixes)
        while lo + 1 < hi:
            mid = (lo+hi)//2
            if self.area(int(prefixes[mid])) <= limit:
                lo = mid
            else:
                hi = mid
        count = int(prefixes[lo])
        area = self.area(count)
        assert area <= limit
        if hi < len(prefixes):
            assert self.area(int(prefixes[hi])) > limit
        return count, area

    def audit(self, count):
        # Distribute the intersection over the union, using the reverse polygon order.
        combined = self.geometry(count)
        separate = shapely.union_all(shapely.intersection(self.disks[:count][::-1], self.domain))
        overlap_difference_m2 = float(shapely.symmetric_difference(combined, separate).area)
        assert overlap_difference_m2 < 1e-4, overlap_difference_m2
        return overlap_difference_m2


def area_fn(prior, geometry):
    lonlat = transform(prior.FROM.transform, geometry)
    return sum(abs(prior.GEOD.geometry_area_perimeter(orient(p, 1))[0])
               for p in shapely.get_parts(lonlat) if p.geom_type == "Polygon")/1e6


def water_domain(prior, ctx):
    ctx, expected = prior.attach_reference_geometry(ctx)
    common = transform(prior.TO.transform, shapely.segmentize(ctx["common"], .001))
    coast = transform(prior.Transformer.from_crs(5070,32618,always_xy=True).transform,
                      shapely.segmentize(ctx["water"], 70))
    water = ctx["domain"].intersection(coast).intersection(common)
    area = area_fn(prior, water)
    assert abs(area-expected) < 1e-10
    return ctx, water, area


def prepare(prior, background, day):
    ctx, xy, values, summary = background.observed(prior, day)
    ctx, water, area = water_domain(prior, ctx)
    geometry = {}
    for name in ARMS:
        order = np.argsort(-values[name], kind="stable")
        scores = values[name][order]
        prefixes = complete_prefixes(scores)
        assert 20 in prefixes
        above = int((scores >= 4.).sum())
        for radius in RADII:
            route = Route(xy[order], radius, water, lambda g: area_fn(prior,g))
            budgets = [route.fixed_budget(f*area, prefixes) for f in FRACTIONS]
            geometry[name,radius] = dict(centers=xy[order],
                boundaries=prefixes, route=route, budgets=budgets, threshold_4=above)
    return dict(context=ctx, geometry=geometry, candidates=len(xy), area=area,
                background_recounts=summary["exact_geometry_full_mask_checks"])


def dose(prior, plans, day, historical):
    area = plans["area"]
    ref = prior.source_refs(plans["context"])["bracket60"]
    ref_xy = np.column_stack(prior.TO.transform(*ref.T))
    n = len(ref)
    assert n == historical["reference_count"]
    assert abs(historical["area_km2"]-area) < 1e-10
    required = ceil(.8*n)
    ref_points = shapely.points(ref_xy)
    plans_by_route = {}
    independent_geometries, independent_reference_checks = 0, 0
    worst_difference = 0.
    for (name, radius), unscored in plans["geometry"].items():
        centers, boundaries = unscored["centers"], unscored["boundaries"]
        route = unscored["route"]
        search_radius = np.linalg.norm(ref_xy[:,None,:]-centers[None,:,:], axis=2) <= radius
        by_prefix = np.count_nonzero(np.maximum.accumulate(search_radius, axis=1), axis=0)
        enough = [int(p) for p in boundaries if p>0 and by_prefix[p-1]>=required]
        selected, details = {}, {}

        def describe(count):
            nonlocal independent_geometries, independent_reference_checks, worst_difference
            if count not in selected:
                expected = int(by_prefix[count-1]) if count else 0
                g = route.geometry(count)
                same = shapely.covers(g, ref_points)
                distances = np.any(search_radius[:,:count], axis=1)
                np.testing.assert_array_equal(same, distances)
                assert same.sum() == expected
                delta = route.audit(count)
                independent_geometries += 1
                independent_reference_checks += len(same)
                worst_difference = max(worst_difference, delta)
                calc = route.area(count)
                matched = prior.match(ref, centers[:count])["120"]
                selected[count] = dict(regions=count, area_km2=calc, percent_exposure=100*calc/area,
                                       reference_centers_in_regions=expected,
                                       conventional_center_matches_in_120m=int(matched))
            return selected[count]

        for ratio, (count, _) in zip(FRACTIONS,unscored["budgets"], strict=True):
            details[str(round(100*ratio))] = describe(count)
        data = dict(fixed_area_percent=details, fixed_top20=describe(20),
                    fixed_z4=describe(unscored["threshold_4"]),
                    all_regions=describe(len(centers)),
                    first_prefix_reaching_recall80=None if not enough else describe(enough[0]))
        h = historical["outcomes"][name]
        assert data["fixed_top20"]["conventional_center_matches_in_120m"] == h["top20"]
        assert data["fixed_z4"]["conventional_center_matches_in_120m"] == h["threshold_4"]["matched"]
        assert data["all_regions"]["conventional_center_matches_in_120m"] == h["all_candidates"]["matched"]
        plans_by_route.setdefault(name, {})[str(radius)] = data
    return dict(reference_count=n, target_count=required, area_km2=area, candidates=plans["candidates"],
                route_options=plans_by_route, independently_intersected_unions=independent_geometries,
                independently_checked_reference_points=independent_reference_checks,
                maximum_union_area_symmetric_difference_m2=worst_difference,
                reference_counts_consistent_with_old_matches=True)


def main():
    root = Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
    sys.path.insert(0, str(root/"denmark_sar_teacher/private/geodeps"))
    prior = load("newark_route_geometry", PUBLIC/"newark_local_range_rerank"/"experiment.py")
    background = load("newark_route_rank", PUBLIC/"newark_cross_context"/"study.py")
    historical = prior.READ(PUBLIC/"newark_cross_context"/"results.json")["days"]
    plans = {day:prepare(prior,background,day) for day in DAYS}
    # All fixed route ordering and budgets are computed before either reference is opened.
    days = {day:dose(prior,plans[day],day,historical[day]) for day in DAYS}
    report = dict(days=days, input_pulses=64, candidate_sets_unchanged=True,
                  qualified_reference="bracket60_same_fixed_charted_cells",
                  budget_fractions=FRACTIONS, radii_m=RADII, polygon_vertices=4*CIRCLE_SEGMENTS_PER_QUADRANT,
                  routes_and_budgets_precede_reference=True, workflow_runtime_measured=False,
                  real_aperture_input_volume_measured=False, true_false_alarm_and_precision=None,
                  formal_confirmation="unscored")
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for day, findings in days.items():
        print(day,findings["reference_count"],findings["independently_intersected_unions"],
              {k:{r:item["first_prefix_reaching_recall80"] for r,item in v.items()}
               for k,v in findings["route_options"].items()},flush=True)


if __name__ == "__main__":
    main()

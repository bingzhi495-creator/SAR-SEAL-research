"""Audit a retrospective platform catalogue on fixed West native RD alarm streams."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SHIFTS = {
    "common_actual": (0., 0.), "east": (1200., 0.), "west": (-1200., 0.),
    "north": (0., 1200.), "south": (0., -1200.),
}
RADIUS = 200.
EARTH_RADIUS = 6371008.8


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timing(row):
    _, _, years, installed, removed = row
    return {int(y) for y in re.findall(r"\b\d{4}\b", years or "")}, (
        int(installed) if installed else None
    ), (int(removed) if removed else None)


def strict_age(row, month):
    years, installed, removed = timing(row)
    return {2019, 2020} <= years and (installed is None or installed < 202007) and (
        removed is None or removed > month
    )


def annual_window(row, month):
    years, installed, removed = timing(row)
    return 2020 in years and (installed is None or installed < month) and (
        removed is None or removed > month
    )


def centres_in_mask(xy, aff, mask):
    col, row = (~aff) * (xy[:, 0], xy[:, 1])
    safe = np.isfinite(row) & np.isfinite(col) & (row >= 0) & (col >= 0)
    safe &= (row < mask.shape[0]) & (col < mask.shape[1])
    flags = np.zeros(len(xy), bool)
    y, x = np.floor(row[safe]).astype(int), np.floor(col[safe]).astype(int)
    flags[safe] = mask[y, x]
    return flags


def xyz(xy, inverse):
    lon, lat = np.deg2rad(inverse.transform(xy[:, 0], xy[:, 1]))
    pts = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return EARTH_RADIUS * pts


def intersects(points, sites):
    # Independent dense direct distance check keeps ties and counts distinct catalogue centres.
    if not len(sites):
        return np.zeros(len(points), bool), 0
    near = cKDTree(sites).query_ball_point(points, RADIUS)
    flags = np.asarray([bool(ids) for ids in near], bool)
    all_near = set(idx for group in near for idx in group)
    exact = np.sum((points[:, None, :] - sites[None, :, :]) ** 2, axis=2) <= RADIUS**2
    np.testing.assert_array_equal(flags, np.any(exact, axis=1))
    assert len(all_near) == np.any(exact, axis=0).sum()
    return flags, len(all_near)


def marks_dict(rows):
    return dict(Counter(k for _, k in rows))


def calculate(scorer, guard, day, data, first, gate, sites, programme,
              catalogue, expected_counts):
    from grid import common

    _, _, _, _, _, _, forward, _ = common(day)
    xy = np.column_stack(forward.transform(*sites.T))
    month = int(day[:6])
    strict = np.array([strict_age(row, month) for row in catalogue], bool)
    annual = np.array([annual_window(row, month) for row in catalogue], bool)
    dated = strict & np.array([timing(row)[1] is not None for row in catalogue], bool)
    results, values = {}, {}
    previous, history, _ = programme
    recorded = expected_counts["days"][day]
    for scope, (raw, refs, area, aff, inverse) in guard.mask_banks(day, data):
        compact = raw[raw[:, 0] >= first["compact"]]
        calls, features, measured, _, _, _ = guard.phase.probe_calls(day, compact)
        np.testing.assert_array_equal(compact, calls)
        keep = (~measured) | (features[:, guard.phase.ARMS.index("phase256")] >= gate)
        compact = compact[keep]
        truth = np.array([kind for _, kind in scorer.mark(compact, refs, aff, inverse)])
        centres = np.array([pt for _, pt, _ in previous.xyz(compact, inverse, aff)])
        ref_xyz = np.array([pt for _, pt in refs])
        existing = previous.veto(history, centres)["two_dates"]
        with np.load(data/"west_echo_only_route"/f"{day}_echo.npz", allow_pickle=False) as cache:
            wet = cache["full_mask" if scope == "full" else "sub_mask"]
        assert math.isclose(wet.sum() * 0.0004, area, abs_tol=1e-8, rel_tol=0)
        valid = centres_in_mask(xy, aff, wet)
        shifts = {key: xy + offset for key, offset in SHIFTS.items()}
        common_ok = strict & np.logical_and.reduce([centres_in_mask(row, aff, wet) for row in shifts.values()])
        catalogue_by_rule = {
            "older": xyz(np.unique(xy[valid & strict], axis=0), inverse),
            "explicit_installation_month": xyz(np.unique(xy[valid & dated], axis=0), inverse),
            "annual_2020": xyz(np.unique(xy[valid & annual], axis=0), inverse),
            **{k: xyz(np.unique(v[common_ok], axis=0), inverse) for k,v in shifts.items()}
        }
        contact, vetoes = {}, {"phase": np.zeros(len(compact), bool), "existing_two_dates": existing}
        after_existing = ~existing
        for key, points in catalogue_by_rule.items():
            nearby, alarm_sites = intersects(centres, points)
            ref_near, reference_sites = intersects(ref_xyz, points)
            contact[key] = dict(
                catalogue_centres=len(points), matched_alarm_centres=alarm_sites,
                checked_ref_catalogue_centres=reference_sites,
                alarm_roles=dict(Counter(truth[nearby])),
                alarm_roles_remaining_after_existing=dict(Counter(truth[nearby & after_existing])),
                reference_roles=dict(Counter(k for (k,_), ok in zip(refs, ref_near, strict=True) if ok)),
            )
            vetoes[key] = nearby
        vetoes["existing_plus_older"] = existing | vetoes["older"]
        locks = {"original_route": first["compact"]}
        role_lists = {k: scorer.mark(compact[~flag],refs,aff,inverse) for k,flag in vetoes.items()}
        for ours, before in (("phase","original"),("existing_two_dates","two_dates")):
            assert marks_dict(role_lists[ours]) == recorded[scope]["earlier_catalogue_veto"][before]["locked"]["full_gate_alarms"]["breakdown"]
        n = sum(role=="ship" for role,_ in refs)
        score = {k: scorer.summaries(rows,n,area,locks) for k,rows in role_lists.items()}
        values[scope] = n, area, role_lists
        results[scope] = dict(
            scope_ships=n, area_km2=area, frozen_phase_alarms=len(compact),
            all_author_centres_in_scope=int(np.count_nonzero(valid)),
            site_alarm_and_reference_contacts=contact, fixed_and_rank=score
        )
    return results, values


def run(data, project):
    sys.path.insert(0,str(PUBLIC/"echo_native_confirmation"))
    import confirm_native as base
    scorer, old, first, _ = base.prepare(data, project)
    prev = load_module("earlier_confirm_history", PUBLIC/"native_confirm_error_strata"/"audit.py")
    archive = load_module("confirmed_platform_download", PUBLIC/"west_catalogue_asof"/"overlap.py")
    baseline = base.get(PUBLIC/"echo_native_confirmation"/"calibration.json")
    history_report = base.get(PUBLIC/"native_confirm_error_strata"/"results.json")
    phase = prev.restore_gate(data, project, scorer, old, first, baseline)
    history = prev.older_catalogue()
    catalogue = archive.read_catalogue(data.resolve())
    sites = np.array([row[:2] for row in catalogue], dtype=float)
    collected, daily = defaultdict(dict), {}
    for day in base.DAYS:
        daily[day], tables = calculate(scorer, base, day, data, first, phase, sites,
                                       history, catalogue, history_report)
        for scope, triple in tables.items():
            collected[scope][day] = (*triple, {})
    combined = {}
    for scope, records in collected.items():
        n = sum(v[0] for v in records.values())
        area = sum(v[1] for v in records.values())
        arms = defaultdict(list)
        for _, _, table, _ in records.values():
            for key, rows in table.items():
                arms[key].extend(rows)
        all_scores = {k: scorer.summaries(sorted(rows,key=lambda val:-val[0]),n,area,
                                           {"original_route":first["compact"]})
                      for k,rows in arms.items()}
        combined[scope] = dict(reference_ships=n, area_km2=area, fixed_and_rank=all_scores)
    assert daily[base.DAYS[0]]["full"]["all_author_centres_in_scope"] == 24
    assert daily[base.DAYS[1]]["full"]["all_author_centres_in_scope"] == 34
    output=dict(catalogue_publication_year=2026, catalogue_md5=archive.EXPECTED,
                radius_m=RADIUS, common_site_shift_m=1200, daily=daily, combined=combined,
                retrospective=True, formal_confirmation_scored=False)
    base.save(HERE/"results.json",output)
    for name, tab in combined.items():
        print(name,{k:v["locked"]["original_route"]["breakdown"] for k,v in tab["fixed_and_rank"].items()},flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    args=cli.parse_args()
    run(args.data,args.project)

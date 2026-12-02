"""Exact historical candidate prefix oracles with matched randomized range bands."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import csv
import json
from pathlib import Path
import stat
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "chart_order_limit"))
import bounds
from verify import enum_scene, frontier

DAYS = ("20200824", "20200910")
SEEDS = (11, 29, 47, 83, 113)
SCOPES = {"full": "full_supported", "sub": "external_supported"}
ORIG_CUT = -2.3752784729003906


@lru_cache(None)
def ordinary(path):
    assert "private" not in (x.lower() for x in path.parts)
    for item in (path, *path.parents):
        assert not item.is_symlink(), item
        attributes = getattr(item.stat(), "st_file_attributes", 0)
        assert not (attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)), item
    return path


def read(path):
    return json.loads(ordinary(path).read_bytes())


def utm(lon,lat):
    # Standard WGS84 / UTM zone 31N forward series, metres.
    ell=.0066943799901413165
    pp=ell/(1-ell)
    phi,lam=np.deg2rad(lat),np.deg2rad(lon-3.)
    s,c=np.sin(phi),np.cos(phi)
    n=6378137./np.sqrt(1-ell*s*s)
    t=np.tan(phi)**2
    k=pp*c*c
    a=c*lam
    m=6378137.*((1-ell/4-3*ell**2/64-5*ell**3/256)*phi
                 -(3*ell/8+3*ell**2/32+45*ell**3/1024)*np.sin(2*phi)
                 +(15*ell**2/256+45*ell**3/1024)*np.sin(4*phi)
                 -35*ell**3/3072*np.sin(6*phi))
    x=500000.+.9996*n*(a+(1-t+k)*a**3/6+(5-18*t+t*t+72*k-58*pp)*a**5/120)
    y=.9996*(m+n*np.tan(phi)*(a*a/2+(5-t+9*k+4*k*k)*a**4/24+
               (61-58*t+t*t+600*k-330*pp)*a**6/720))
    return [x,y]

def xyz(lon,lat):
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return 6371008.8*np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],axis=-1)

def inverse_utm(xy):
    ell=.0066943799901413165
    pp=ell/(1-ell); e=(1-np.sqrt(1-ell))/(1+np.sqrt(1-ell))
    x,y=xy.T
    m=y/.9996
    mu=m/(6378137.*(1-ell/4-3*ell**2/64-5*ell**3/256))
    phi=(mu+(3*e/2-27*e**3/32)*np.sin(2*mu)+(21*e**2/16-55*e**4/32)*np.sin(4*mu)
        +151*e**3/96*np.sin(6*mu)+1097*e**4/512*np.sin(8*mu))
    s,c=np.sin(phi),np.cos(phi); t=np.tan(phi)**2;k=pp*c*c
    n=6378137./np.sqrt(1-ell*s*s);r=6378137.*(1-ell)/(1-ell*s*s)**1.5
    d=(x-500000.)/(n*.9996)
    lat=phi-(n*np.tan(phi)/r)*(d*d/2-(5+3*t+10*k-4*k*k-9*pp)*d**4/24
            +(61+90*t+298*k+45*t*t-252*pp-3*k*k)*d**6/720)
    lon=(d-(1+2*t+k)*d**3/6+(5-2*k+28*t-3*k*k+8*pp+24*t*t)*d**5/120)/c
    return xyz(np.rad2deg(lon)+3.,np.rad2deg(lat))


def points(calls, origin):
    return origin + 20 * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))


def origin(data, day, calls):
    with np.load(ordinary(data / "historical_image_repeat" / f"{day}.npz"), allow_pickle=False) as z:
        start, count, _ = z["counts"]
        original = z["xy"][start:start + count]
    selected = calls[calls[:, 0] >= ORIG_CUT]
    assert len(selected) == count
    values = original - points(selected, np.zeros(2))
    assert np.max(np.ptp(values, axis=0)) < 1e-8
    assert np.allclose(np.mod(values[0], 20), 0, rtol=0, atol=1e-8)
    return values[0]


def references(project, data, day, reference_origin):
    scene = read(project / "later_acquisitions" / day / "reference.json")["product"]
    grouped = defaultdict(list)
    with ordinary(project / "engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["SLC_product_identifier"] == scene:
                grouped[row["detect_id"]].append(row)
    tiles = data / "dense_later_replay" / day
    manifest = read(tiles / "grid.json")
    names = set(manifest["files"])
    mask_path = data / "multidate_dense_control" / f"{day}_domain.npz"

    @lru_cache(None)
    def bitmap(name):
        with np.load(ordinary(tiles / name), allow_pickle=False) as z:
            return z["offset"], z["domain"]

    found = {scope: [] for scope in SCOPES}
    x0, y0 = reference_origin
    with np.load(ordinary(mask_path), allow_pickle=False) as sub:
        for sight in grouped.values():
            places = {(float(r["detect_lon"]), float(r["detect_lat"])) for r in sight}
            lon, lat = places.pop()
            assert not places
            x, y = utm(lon, lat)
            col, row = int(np.floor((x - x0) / 20)), int(np.floor((y0 - y) / 20))
            r, c = row // 512 * 512, col // 512 * 512
            name = f"{r}_{c}.npz"
            if name not in names:
                continue
            (r0, c0), mask = bitmap(name)
            if not mask[row - r0, col - c0]:
                continue
            confidence = {s["confidence"].strip().upper() for s in sight}
            role = {s["is_vessel"].strip().lower() for s in sight}
            assert len(confidence) == len(role) == 1
            label = "uncertain"
            if confidence.pop() in ("HIGH", "MEDIUM"):
                label = {"true": "ship", "false": "nonship"}.get(role.pop(), "uncertain")
            event = (label, xyz(lon, lat))
            found["full"].append(event)
            slot = name.removesuffix(".npz")
            if slot in sub and sub[slot][row - r, col - c]:
                found["sub"].append(event)
    return found


def load_scenes(project, data):
    derived = data / "native_rd_chart_rerank" / "derived"
    archive = read(PUBLIC / "native_rd_chart_rerank" / "results.json")
    expected_chart = read(PUBLIC / "chart_order_limit" / "results.json")
    scenes = {scope: [] for scope in SCOPES}
    bands = {scope: [] for scope in SCOPES}
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    for day in DAYS:
        with np.load(ordinary(derived / f"{day}_full_scores.npz"), allow_pickle=False) as a:
            grid_origin = origin(data, day, a["base"])
        refs = references(project, data, day, grid_origin)
        for scope in SCOPES:
            key = f"{day}_{scope}"
            with np.load(ordinary(derived / f"{key}_scores.npz"), allow_pickle=False) as a:
                calls = a["base"]
            with np.load(ordinary(derived / f"{key}_association.npz"), allow_pickle=False) as a:
                owners, effective = a["selected"], a["valid"]
            suffix = "" if scope == "full" else "_sub"
            with np.load(ordinary(data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz"),
                         allow_pickle=False) as z:
                np.testing.assert_array_equal(z["ordinary"], calls)
            with np.load(ordinary(data / "native_rd_candidate_band" / f"{key}_columns.npz"),
                         allow_pickle=False) as z:
                np.testing.assert_array_equal(z["source"], owners)
                column = z["col"]
            assert np.all(np.diff(calls[:, 0]) <= 0) and len(np.unique(calls[:, 1:], axis=0)) == len(calls)
            assert np.all((owners >= 0) & (effective >= 1) & (column >= 0.) & (column <= 511.))
            band = np.floor((column + .5) / 32 - 1.5).astype(int).clip(0, 12)
            assert np.isfinite(column).all()
            packet = archive["reference"][key]
            tags, positions = map(np.asarray, zip(*refs[scope], strict=True))
            assert dict(Counter(tags)) == packet["roles"]
            xyz_calls = inverse_utm(points(calls, grid_origin))
            active = np.flatnonzero(tags == "ship")
            ship_index = {int(j): i for i, j in enumerate(active)}
            neighbors, kinds = [], []
            for p, prox in zip(xyz_calls, cKDTree(positions).query_ball_point(xyz_calls, 200), strict=True):
                nearest = sorted(prox, key=lambda j: np.linalg.norm(p - positions[j]))
                ships = [ship_index[j] for j in nearest if j in ship_index]
                neighbors.append(ships)
                kinds.append(bounds.SHIP if ships else bounds.IGNORE if "uncertain" in tags[nearest]
                             else bounds.EXPLICIT if nearest else bounds.UNKNOWN)
            sc = bounds.Scene(day, calls[:, 0], owners, np.asarray(kinds), neighbors, len(active),
                              float(packet["area_km2"]), xyz_calls, refs[scope])
            expected_info = expected_chart[scope]["by_day"][day]
            assert bounds.describe(sc) == expected_info, (scope, day)
            info = archive["pooled"][scope]["models"]["base"]["ranking"]["first_group_at_recall80"]
            assert "threshold" in info
            scenes[scope].append(sc)
            bands[scope].append(band)
        print("matched ordinary reference graph", day, flush=True)

    for scope, banks in scenes.items():
        check = archive["pooled"][scope]["models"]["base"]["ranking"]["first_group_at_recall80"]
        rows = []
        for bank in banks:
            chosen = np.flatnonzero(bank.score >= check["threshold"])
            marked, merged = mark_scene(bank.events, [(bank.score[i], bank.points[i], "mosaic") for i in chosen])
            assert merged == 0
            rows.extend(role for _, role in marked)
        assert Counter(rows) == check["breakdown"], scope
    return scenes, bands


def shuffle_groups(scene, nominal, rng):
    replaced = nominal.copy()
    exchangeable, strata = 0, 0
    for chart in np.unique(scene.owner):
        idx = np.flatnonzero(scene.owner == chart)
        for section in np.array_split(idx, min(4, max(1, len(idx) // 8))):
            strata += 1
            old = nominal[section]
            if len(np.unique(old)) > 1:
                exchangeable += len(section)
                replaced[section] = rng.permutation(old)
            assert np.array_equal(np.bincount(replaced[section], minlength=13),
                                  np.bincount(old, minlength=13))
    assert len(np.unique(scene.owner * 13 + replaced)) == len(np.unique(scene.owner * 13 + nominal))
    return replaced, dict(exchangeable=exchangeable, changed=int(np.count_nonzero(replaced != nominal)), strata=strata)


def optimum(scenes, target, budget, published=None):
    options, per_date = [], {}
    for sc in scenes:
        cases, details = enum_scene(sc)
        options.extend(cases)
        per_date[sc.day] = details
    surfaces = {kind: frontier(options, kind)[0] for kind in ("optimal", "greedy")}
    outcome = {}
    for kind, front in surfaces.items():
        cheapest = min((cost, h) for h, (cost, _) in front.items() if h >= target)
        outcome[kind] = dict(minimum_extras=int(cheapest[0]), hits_at_minimum=int(cheapest[1]),
                             max_hits_at_extra_limit={str(cap): max(h for h, (cost, _) in front.items()
                                                                    if cost <= cap)
                                                      for cap in (0, 3)})
    optimistic, greedy = outcome["optimal"], outcome["greedy"]
    if published:
        assert optimistic["minimum_extras"] == published["minimum_for_at_least_target"]
        assert optimistic["max_hits_at_extra_limit"][str(budget)] == published["max_hits_at_density_budget"]
        assert optimistic == greedy
    requests = {target, *greedy["max_hits_at_extra_limit"].values()}
    witnesses = {}
    for n in sorted(requests):
        res = bounds.solve(scenes, n, False)
        assert res["proven_lower"] == min(cost for h, (cost, _) in surfaces["optimal"].items() if h >= n)
        if optimistic == greedy:
            assert res["equal_feasible_upper_bound"]
        witnesses[str(n)] = res
    return dict(frontier=outcome, integer_witnesses=witnesses, components=per_date)


def run(project, data, output):
    base, nominal = load_scenes(project, data)
    old = read(PUBLIC / "range_band_order_limit" / "results.json")
    summary = dict(seeds=SEEDS, source_reference="official public SLCvalidation, ordinary geometry caches",
                   formal_confirmation_scored=False, candidate_training_run=False, scopes={})
    for scope, bank in base.items():
        spec = old[scope]
        for key, value in dict(candidates=sum(len(v.score) for v in bank),
                               area_km2=sum(v.area for v in bank),
                               ships=sum(v.ship_count for v in bank)).items():
            assert abs(spec[key] - value) < 1e-8
        report = {key: spec[key] for key in ("ships", "target", "area_km2", "budget", "candidates")}
        summary["scopes"][scope] = report
        real = [replace(s, owner=s.owner * 13 + g) for s, g in zip(bank, nominal[scope], strict=True)]
        assert sum(len(np.unique(s.owner)) for s in real) == spec["partitions"]["nominal_band"]["observed_groups"]
        report["nominal_bands"] = optimum(real, spec["target"], spec["budget"],
                                          spec["partitions"]["nominal_band"]["bounds"]["all_extras"])
        print(scope, "real bands", report["nominal_bands"]["frontier"], flush=True)
        randomized = []
        for seed in SEEDS:
            assigned, details = [], {}
            for s, group in zip(bank, nominal[scope], strict=True):
                rng = np.random.default_rng([seed, int(s.day), int(scope == "sub")])
                new, details[s.day] = shuffle_groups(s, group, rng)
                assigned.append(replace(s, owner=s.owner * 13 + new))
            result = optimum(assigned, spec["target"], spec["budget"])
            randomized.append(dict(seed=seed, shuffle=details, **result))
            print(scope, seed, result["frontier"], flush=True)
        report["randomized"] = randomized
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.project.resolve(), args.data.resolve(), args.output)

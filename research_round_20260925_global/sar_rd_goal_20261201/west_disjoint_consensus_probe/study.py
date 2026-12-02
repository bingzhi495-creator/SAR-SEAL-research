"""Conditional ship/nonship comparison for fixed disjoint native RD windows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from extract import FREQUENCY, HERE, METRICS, VIEWS, extract
from measure import DAYS, choose, matching, measure as nested_measure, raw_paths

OLD_ROOT = HERE.parent / "west_nested_rd_observability"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(items):
    return dict(median=np.median(items, axis=0).tolist(),
                ship_higher=(items > 0).sum(axis=0).tolist(), ties=(items == 0).sum(axis=0).tolist(),
                ship_lower=(items < 0).sum(axis=0).tolist())


def summarize(pairs):
    payload = {"pair_count": len(pairs)}
    if not pairs:
        return payload
    per = np.stack([ship["readouts"] - nonship["readouts"] for ship, nonship in pairs])
    per = np.concatenate((per, per.mean(axis=1, keepdims=True)), axis=1)
    assert per.shape[1:] == (3, len(FREQUENCY), len(VIEWS), len(METRICS))
    frequencies = [per[:, :, k] for k in range(len(FREQUENCY))]
    frequencies.append(frequencies[0] - frequencies[1])
    for name, view_rows in zip((*FREQUENCY, "true_minus_offset"), frequencies, strict=True):
        point = {}
        for v, view in enumerate(VIEWS):
            for m, stat in enumerate(METRICS):
                per_pair = view_rows[:, :, v, m]
                point[view+"/"+stat] = describe(per_pair)
                if view not in ("center64", "occurrence"):
                    point[view+"_minus_center64/"+stat] = describe(per_pair - view_rows[:, :, 0, m])
        payload[name] = point
    return payload


def one(data, day, old):
    bank, observed = raw_paths(day)
    refs, assignment, series, coverage = choose(data, day, bank)
    assert observed == old["source"] and coverage == old["geometry"]
    jobs = defaultdict(list)
    for i, (key, center, row, col, nominal) in assignment.items():
        jobs[key].append((i, (center, row, col), nominal))
    max_error = 0.
    for key, sites in jobs.items():
        swath, _, vv, vh, _ = bank[key]
        paths = (vv, vh)
        raw = tuple(np.load(p, mmap_mode="r", allow_pickle=False) for p in paths)
        geometry, old_swath = series[key]
        assert swath == old_swath
        for i, at, nominal in sites:
            spectra, power = zip(*(extract(a, p, *at) for a, p in zip(raw, geometry, strict=True)))
            values = np.stack(spectra)
            for pol, (a, p) in enumerate(zip(raw, geometry, strict=True)):
                baselines, old_power = nested_measure(a, p, *at)
                delta = [abs(old_power - power[pol])]
                for f, name in enumerate(("real", "offset")):
                    for v, width in enumerate((64, 256)):
                        delta.append(abs(baselines[name+str(width)][1] - values[pol, f, v, 1]))
                max_error = max(max_error, max(delta))
            refs[i].update(status="measured", swath=swath, power=power[1],
                           readouts=values, nominal=nominal)
    assert max_error < 2e-12
    output = dict(scope={}, reconstructed_old_readout_max_error=max_error, selected_chips=len(jobs),
                  site_measurements=len(assignment))
    for key, prior in old["scopes"].items():
        rows = [r for r in refs if r["scope"] == key]
        pairs, matching_graph = matching(rows, "ship", "nonship", size=True)
        assert Counter(r["role"] for r in rows) == prior["references"]
        assert Counter(r["role"] for r in rows if r["status"] == "measured") == prior["measured"]
        assert matching_graph == prior["match_options"] and len(pairs) == prior["paired"]["pairs"]
        strict = [(u, v) for u, v in pairs if u["nominal"] and v["nominal"]]
        assert len(strict) == prior["fixed_pairs_inside_both_nominal_apertures"]["pairs"]
        output["scope"][key] = dict(all_matched=summarize(pairs),
                                     both_windows_inside_nominal_aperture=summarize(strict))
    return output


def main(data):
    old = read(OLD_ROOT / "results.json")
    assert old["formal_confirmation"] == "unscored"
    results = {}
    for day in DAYS:
        results[day] = one(data, day, old["dates"][day])
        print(day, {k: x["all_matched"]["pair_count"] for k, x in results[day]["scope"].items()},
              results[day]["reconstructed_old_readout_max_error"], flush=True)
    axes = dict(polarizations=["vv", "vh", "mean"], frequency=list(FREQUENCY),
                views=list(VIEWS), metrics=list(METRICS))
    outcome = dict(axes=axes, dates=results, new_whole_scene_scoring=False,
                   formal_confirmation="unscored")
    (HERE / "results.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)

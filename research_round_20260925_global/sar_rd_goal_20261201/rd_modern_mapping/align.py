"""Fit fixed early-day ridge maps, then test controlled paired retrieval."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from paired import read_data

HERE = Path(__file__).resolve().parent
ALPHA = 10.0


def standardizer(x):
    center = x.astype("f8").mean(axis=0)
    scale = x.astype("f8").std(axis=0)
    scale = np.maximum(scale, max(float(np.median(scale)) * 0.01, 1e-8))
    return lambda v: (v - center) / scale


def linear_map(x, y):
    mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
    x, y = x - mean_x, y - mean_y
    if x.shape[1] < x.shape[0]:
        weight = np.linalg.solve(x.T @ x + ALPHA * np.eye(x.shape[1]), x.T @ y)
    else:
        weight = x.T @ np.linalg.solve(x @ x.T + ALPHA * np.eye(len(x)), y)
    return lambda v: (v - mean_x) @ weight + mean_y


def margin(query, reference, other):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    reference = unit(reference)
    return np.sum(unit(query) * (reference - reference[other]), axis=1)


def count(d):
    assert np.all(np.isfinite(d))
    return dict(n=len(d), wins=int(np.sum(d > 1e-10)), ties=int(np.sum(np.abs(d) <= 1e-10)),
                mean_margin=float(d.mean()) if len(d) else None,
                median_margin=float(np.median(d)) if len(d) else None)


def spaces(train, test, apply, route):
    """Use column statistics and brightness fits solely from eligible early pairs."""
    early = {}
    later = {}
    for domain in ("sar", "rd"):
        low = domain + "_brightness"
        keys = (domain, domain + "_target", domain + "_fake")
        if route == "brightness":
            transform = standardizer(train[low][apply])
            early[domain] = transform(train[low][apply])
            later[domain] = transform(test[low])
            continue
        transform = standardizer(train[domain][apply])
        early[domain] = transform(train[domain][apply])
        later.update({name: transform(test[name]) for name in keys})
        if route == "residual":
            prep = standardizer(train[low][apply])
            remove = linear_map(prep(train[low][apply]), early[domain])
            early[domain] -= remove(prep(train[low][apply]))
            later[domain] -= remove(prep(test[low]))
    return early, later


def compare(early, later, wrong_early, wrong_late):
    out = {"direct": margin(later["rd"], later["sar"], wrong_late)}
    mapping = linear_map(early["rd"], early["sar"])
    wrong_mapping = linear_map(early["rd"], early["sar"][wrong_early])
    query = mapping(later["rd"])
    out["paired"] = margin(query, later["sar"], wrong_late)
    out["shuffled"] = margin(wrong_mapping(later["rd"]), later["sar"], wrong_late)
    if "sar_target" in later:
        for mode in ("target", "fake"):
            out["sar_" + mode] = margin(query, later["sar_" + mode], wrong_late)
            out["rd_" + mode] = margin(mapping(later["rd_" + mode]), later["sar"], wrong_late)
    return out


def range_order(train, test, eligible, early_wrong, wrong):
    """Fit one transform for every nominal range bin and compare ordered readouts."""
    x, y = train["rd_range"][eligible], train["sar_range"][eligible]
    bins, width = x.shape[1:]
    rd_transform = standardizer(x.reshape(-1, width))
    sar_transform = standardizer(y.reshape(-1, width))
    x, y = rd_transform(x), sar_transform(y)
    true_map = linear_map(x.reshape(-1, width), y.reshape(-1, width))
    wrong_map = linear_map(x.reshape(-1, width), y[early_wrong].reshape(-1, width))

    def apply(mapper, arr):
        return mapper(rd_transform(arr).reshape(-1, width)).reshape(-1, bins * width)

    def refs(arr):
        return sar_transform(arr).reshape(len(arr), bins * width)

    query = apply(true_map, test["rd_range"])
    ref = refs(test["sar_range"])
    out = dict(direct=margin(rd_transform(test["rd_range"]).reshape(-1, bins * width), ref, wrong),
               paired=margin(query, ref, wrong),
               shuffled=margin(apply(wrong_map, test["rd_range"]), ref, wrong),
               reversed_range=margin(query, refs(test["sar_range"][:, ::-1]), wrong))
    for mode in ("target", "fake"):
        out["sar_" + mode] = margin(query, refs(test["sar_" + mode + "_range"]), wrong)
        out["rd_" + mode] = margin(apply(true_map, test["rd_" + mode + "_range"]), ref, wrong)
    return out

def report_rows(routes, eligible, mask_ok):
    out = {}
    for name, result in routes.items():
        out[name] = {key: count(result[key][eligible]) for key in ("direct", "paired", "shuffled")}
        if "reversed_range" in result:
            out[name]["reversed_range"] = count(result["reversed_range"][eligible])
        if name not in ("feature", "range_order"):
            continue
        subset = eligible & mask_ok
        occlusion = {"unaltered": count(result["paired"][subset])}
        for domain in ("sar", "rd"):
            removed, fake = result[domain + "_target"][subset], result[domain + "_fake"][subset]
            occlusion[domain] = dict(target=count(removed), sham=count(fake),
                                     sham_minus_target=count(fake - removed))
        out[name]["occlusion"] = occlusion
    return out


def load_features(folder, model, group, part, receipts):
    path = folder / f"{model}_{part}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == receipts["groups"][part]["feature_archive_sha256"]
    with np.load(path, allow_pickle=False) as dst:
        values = dict(dst)
    assert np.array_equal(values["index"], group["index"])
    assert np.array_equal(values["mask_valid"], group["mask_valid"])
    return values


def run(data, project, model):
    groups = read_data(data, project, with_masks=True)
    receipt = json.loads((HERE / f"{model}_features.json").read_text(encoding="utf8"))
    fit, dev = groups["train"], groups["development"]
    folder = data / HERE.name
    train = load_features(folder, model, fit, "train", receipt)
    test = load_features(folder, model, dev, "development", receipt)
    eligible = fit["wrong_valid"]
    row = np.where(eligible)[0]
    inverse = np.full(len(eligible), -1, dtype=int)
    inverse[row] = np.arange(len(row))
    early_wrong = inverse[fit["wrong"][row]]
    assert np.array_equal(np.sort(early_wrong), np.arange(len(row)))
    assert dev["wrong_valid"].all()
    wrong = dev["wrong"]
    assert np.all(wrong != np.arange(len(wrong)))
    mask_ok = dev["mask_valid"] & dev["mask_valid"][wrong]
    routes = {}
    for route in ("feature", "brightness", "residual"):
        early, later = spaces(train, test, eligible, route)
        route_results = compare(early, later, early_wrong, wrong)
        if route != "feature":
            route_results = {key: route_results[key] for key in ("direct", "paired", "shuffled")}
        routes[route] = route_results

    if "rd_range" in train:
        routes["range_order"] = range_order(train, test, eligible, early_wrong, wrong)

    by_day = {str(day): report_rows(routes, dev["day"] == day, mask_ok) for day in np.unique(dev["day"])}
    geo = dev["geographic_external"]
    geo_pair = geo & geo[wrong]
    ship = dev["y"] == 1
    packaged = dict(
        model=model, ridge_alpha=ALPHA, early_pairs=int(eligible.sum()),
        development=report_rows(routes, dev["wrong_valid"], mask_ok),
        by_day=by_day,
        geographic_query_centers=report_rows(routes, geo, mask_ok),
        geographic_both_centers=report_rows(routes, geo_pair, mask_ok),
        reference_ship=report_rows(routes, ship, mask_ok),
        reference_nonship=report_rows(routes, ~ship, mask_ok),
    )
    (HERE / f"{model}_results.json").write_text(
        json.dumps(packaged, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for title, result in (("all", packaged["development"]), *by_day.items(),
                          ("geo", packaged["geographic_query_centers"]),
                          ("geo_pair", packaged["geographic_both_centers"]),
                          ("ship", packaged["reference_ship"]), ("nonship", packaged["reference_nonship"])):
        print(title, {route: {key: val["wins"] for key, val in report.items() if key != "occlusion"} 
              for route, report in result.items()}, result["feature"]["paired"]["n"],
              {domain: [v["target"]["wins"], v["sham"]["wins"], v["sham_minus_target"]["wins"],
                        v["sham_minus_target"]["n"]] for domain, v in result["feature"]["occlusion"].items()
               if domain != "unaltered"}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("model", choices=("dinov2", "pe"))
    args = cli.parse_args()
    run(args.data, args.project, args.model)



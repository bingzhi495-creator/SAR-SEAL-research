"""Build nested aperture features at fixed ordinary proposal locations."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_nested_rd_observability"))
import measure as radar
sys.path.insert(0, str(HERE.parent / "rd_score_matched_suppression"))
import model

WIDTH_ARMS = ("real64", "real128", "real256", "offset256")


def calls_for(data, day):
    scopes = ("train", "full") if day == "20200724" else ("full", "sub")
    return {scope: model.original(day, data, scope) for scope in scopes}


def physical_locations(day, points):
    if day == "20200724":
        _, _, _, _, _, grid, _, forward, inverse = radar.scan.geometry(day)
    else:
        _, _, _, _, grid, _, forward, inverse = radar.common(day)
    aff = grid * radar.scan.geolibs()[0].scale(2)
    world = np.column_stack(aff * (points[:, 1] + .5, points[:, 0] + .5))
    lon, lat = inverse.transform(*world.T)
    return world, lon, lat, forward


def choose_crops(day, points, files):
    xy, lon, lat, forward = physical_locations(day, points)
    tree = cKDTree(xy)
    best = np.full(len(xy), -1.)
    selected = {}
    geometry = {}
    for key, (_, n, _, _, xml) in files.items():
        doc = ET.parse(xml).getroot()
        params = tuple(radar.sensor_parameters(doc, s, n) for s in radar.SAFE)
        geo = params[1][0]
        corners = np.column_stack(forward.transform(geo.longitudes, geo.latitudes))
        mid = corners.mean(axis=0)
        ix = np.asarray(tree.query_ball_point(mid, np.linalg.norm(corners-mid, axis=1).max()+100.),
                        dtype=int)
        if not len(ix):
            continue
        row, col = radar.inverse_bilinear(geo, lat[ix], lon[ix])
        margin = np.minimum.reduce((row, col, 511.-row, 511.-col))
        eligible = (margin >= 0.) & (margin > best[ix])
        j = ix[eligible]
        if not len(j):
            continue
        row, col, margin = row[eligible], col[eligible], margin[eligible]
        center = np.rint(geo.pulse(row) + .5).astype(int)
        valid, nominal = radar.window_support(params, center, row, col, n)
        take = valid[:, -1]
        for entry in zip(j[take], center[take], row[take], col[take], nominal[take, -1], strict=True):
            i, t, r, c, inside = entry
            selected[i] = (key, (t, r, c), inside)
        best[j[take]] = margin[take]
        if take.any():
            geometry[key] = params
    return selected, geometry


def nested_readout(channels, parameters, coord, widths):
    result = [radar.measure(x, prm, *coord)[0]
              for x, prm in zip(channels, parameters, strict=True)]
    return np.stack([np.concatenate([entry[width] for entry in result]) for width in widths])


def scan_day(data, day, folder=HERE, widths=WIDTH_ARMS, extract=nested_readout):
    models = calls_for(data, day)
    sites, inverse = np.unique(np.vstack([t[:, 1:] for t in models.values()]).astype(int),
                              axis=0, return_inverse=True)
    files, source = radar.raw_paths(day)
    assignments, geometry = choose_crops(day, sites, files)
    by_chip = defaultdict(list)
    for i, (key, triple, nominal) in assignments.items():
        by_chip[key].append((i, triple, nominal))
    design = np.zeros((len(sites), len(widths), 4), dtype=np.float32)
    inside = np.zeros(len(sites), dtype=bool)
    measured = np.zeros(len(sites), dtype=bool)
    for key, points in by_chip.items():
        _, _, vv, vh, _ = files[key]
        channels = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (vv, vh)]
        for i, xyz, nominal in points:
            design[i] = extract(channels, geometry[key], xyz, widths)
            inside[i] = nominal
            measured[i] = True
    assert len(assignments) == measured.sum()
    arrays, receipt = {}, {}
    start = 0
    for scope, bank in models.items():
        index = inverse[start:start+len(bank)]
        np.testing.assert_array_equal(sites[index], bank[:, 1:])
        arrays[scope + "_calls"] = bank
        arrays[scope + "_features"] = design[index]
        arrays[scope + "_measured"] = measured[index]
        arrays[scope + "_nominal"] = inside[index]
        receipt[scope] = dict(total=len(bank), measured=int(measured[index].sum()),
                              chosen_crop_also_nominal=int(inside[index].sum()))
        start += len(bank)
    np.savez_compressed(data / folder.name / f"{day}_features.npz", **arrays)
    model.prior.HERE = folder
    model.prior.put(f"geometry_{day}.json", dict(source=source, fixed_scopes=receipt,
        reference_labels_used=False, domain_rule="same selected crop for all widths; maximum crop boundary margin"))
    print(day, receipt, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("date", choices=("20200724", "20200824", "20200910"))
    args = cli.parse_args()
    model.prior.HERE = HERE
    (args.data / HERE.name).mkdir(exist_ok=True)
    scan_day(args.data, args.date)

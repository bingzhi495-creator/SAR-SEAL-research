"""Recover the fixed May development anchors from ordinary released geometry."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_early_extreme_rank"))
from may_admission import DAYS, RADIUS_M, libraries, ordinary, read, recover_domain, references

EXPECTED = {"20200511": (48, 14), "20200514": (79, 37)}


def scene_product(project, day):
    if day not in DAYS:
        raise ValueError("Only the two registered May training acquisitions are admitted")
    root = Path(project) / "third_development_footprint"
    folder = root if day == DAYS[0] else root / "additional" / day
    return read(folder / "reference.json")["product"]


def anchors(data, project, day):
    """Return original (logit,row,col), roles 1=nonship/2=ship, UTM zone and origin."""
    data, project = Path(data).absolute(), Path(project).absolute()
    expected_product = scene_product(project, day)
    libraries(data, project)
    from shapely import intersects_xy
    from score_ground import xyz

    charts = read(project / "intake_local/full_labels/train/patch_to_acquisition.json")
    source, water, _, epsg, origin, inverse = recover_domain(project, day, charts["id_to_sar_product"])
    if source["product"] != expected_product or not 32600 < epsg <= 32660:
        raise ValueError("The registered acquisition has unexpected geometry")

    folder = "early_native_candidate_pool"
    receipt = read(PUBLIC / folder / f"admission_{day}.json")
    with np.load(ordinary(data / folder / f"{day}_train.npz"), allow_pickle=False) as record:
        calls, known = record["calls"], record["is_ship"]
    if (known.dtype != np.bool_ or calls.shape != (len(known), 3)
            or not np.isfinite(calls).all()
            or np.any(np.diff(calls[:, 0]) > 0) or np.any(calls[:, 0] < receipt["threshold"])):
        raise ValueError("The original anchor score and order are inconsistent")
    np.testing.assert_array_equal(calls[:, 1:], calls[:, 1:].astype(int))
    if len(np.unique(calls[:, 1:], axis=0)) != len(calls):
        raise ValueError("Duplicate positions in the fixed anchor bank")

    xy = origin + 20. * (calls[:, [2, 1]] + .5) * [1., -1.]
    lon, lat = inverse.transform(*xy.T)
    if not intersects_xy(water, lon, lat).all():
        raise ValueError("An original anchor has no water footprint at its stored center")
    events, _ = references(project, source, water)
    refs = np.stack([pos for _, pos in events])
    points = np.stack([xyz(y, x) for x, y in zip(lon, lat, strict=True)])
    support = cKDTree(refs).query_ball_point(points, RADIUS_M)
    if any(len(match) != 1 for match in support):
        raise ValueError("A retained May candidate lacks an exclusive reference")
    selected = [matches[0] for matches in support]
    measured = np.array([events[i][0] for i in selected])
    if len(set(selected)) != len(selected) or not np.isin(measured, ("ship", "nonship")).all():
        raise ValueError("May labels require one distinct, definite reference per anchor")
    np.testing.assert_array_equal(known, measured == "ship")
    n_ship, n_nonship = int(known.sum()), int((~known).sum())
    if ((n_ship, n_nonship) != EXPECTED[day]
            or {"ship": n_ship, "explicit_nonship": n_nonship} != receipt["admitted_roles"]):
        raise ValueError("May labels disagree with the archived aggregate receipt")

    return calls, np.where(known, 2, 1).astype(np.int8), epsg - 32600, origin


def verify(data, project):
    results = {}
    for day in DAYS:
        original, roles, zone, _ = anchors(data, project, day)
        counts = Counter(roles.tolist())
        results[day] = dict(public_slc_product=scene_product(project, day),
                            anchors=len(original), definite_ship=counts[2],
                            definite_nonship=counts[1], northern_utm_zone=zone,
                            exact_original_detector_logits=True,
                            distinct_exclusive_reference_matches=len(roles),
                            floats_and_roles_persisted=False)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path)
    settings = parser.parse_args()
    report = dict(role_codes={"known_nonship": 1, "ship": 2},
                  sources=verify(settings.data, settings.project),
                  rescue_or_new_radar_input=False, formal_confirmation_read=False)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if settings.output:
        settings.output.write_text(text, encoding="utf-8")

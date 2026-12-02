"""Replay the earlier two-date explicit-nonship veto on candidate positions."""

from collections import defaultdict
import csv
from functools import lru_cache
from io import StringIO
import json
from pathlib import Path
import stat
import subprocess

import numpy as np
from scipy.spatial import cKDTree


HISTORY = ("20200407", "20200421", "20200511", "20200514", "20200630")
EARTH_RADIUS_M = 6371008.8
RADIUS_M = 200.


def ordinary(path):
    for item in (path, *path.parents):
        if (item.name.casefold() in {"private", "frozen"} or item.is_symlink()
                or getattr(item.stat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError(f"Expected an ordinary local copy: {item}")
    return path


def acquisition_day(product):
    return product.split("_")[5][:8]


def source_role(rows):
    # Use the identity fields retained by the historical collapsed source events.
    values = {"": None, "true": True, "false": False}
    observed = {values[row["is_vessel"].strip().lower()] for row in rows}
    confidences = {row["confidence"].strip().upper() or None for row in rows}
    if len(observed) == 1 and confidences in ({"HIGH"}, {"MEDIUM"}):
        value = observed.pop()
        if value is not None:
            return "ship" if value else "nonship"
    return "unknown"


@lru_cache(maxsize=4)
def catalogue(project):
    roster = ordinary(project / "intake_local/full_labels/train/patch_to_acquisition.json")
    mapping = json.loads(roster.read_text(encoding="utf-8-sig"))["id_to_sar_product"]
    products = sorted({product for product in mapping.values() if acquisition_day(product) in HISTORY})
    if tuple(sorted(map(acquisition_day, products))) != HISTORY:
        raise ValueError("The historical product roster must have one acquisition per registered date")

    path = ordinary(project / "engineering_local/SLCvalidation.csv")
    command = ["rg", "--no-heading", "--no-filename", "-F"]
    for product in products:
        command.extend(["-e", f",{product},"])
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline()
    matched = subprocess.run([*command, str(path)], capture_output=True, check=True, encoding="utf-8")
    groups = defaultdict(list)
    for row in csv.DictReader(StringIO(header + matched.stdout)):
        product = row["SLC_product_identifier"]
        if product not in products:
            raise ValueError("A row did not belong to the registered historical products")
        groups[product, row["detect_id"]].append(row)

    points, roles, days = [], [], []
    for (product, _), rows in sorted(groups.items()):
        positions = {(float(row["detect_lat"]), float(row["detect_lon"])) for row in rows}
        if len(positions) != 1:
            raise ValueError("A source detection had inconsistent coordinates")
        lat, lon = np.deg2rad(positions.pop())
        points.append(EARTH_RADIUS_M * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]))
        roles.append(source_role(rows))
        days.append(acquisition_day(product))
    if set(days) != set(HISTORY):
        raise ValueError("The local historical source did not cover every registered date")
    return cKDTree(points), np.array(roles), np.array(days)


def veto(history, locations):
    tree, roles, days = history
    locations = np.asarray(locations)
    if locations.ndim != 2 or locations.shape[1] != 3 or not np.isfinite(locations).all():
        raise ValueError("Expected finite (N,3) Earth-centred candidate coordinates in metres")
    vetoed = np.zeros(len(locations), dtype=bool)
    for index, neighbors in enumerate(tree.query_ball_point(locations, RADIUS_M)):
        if neighbors and np.all(roles[neighbors] == "nonship"):
            vetoed[index] = len(np.unique(days[neighbors])) >= 2
    return vetoed


def two_dates(project, location_xyz):
    """Veto a candidate with all neighbors explicit nonships on at least two earlier dates."""
    return veto(catalogue(Path(project).absolute()), location_xyz)

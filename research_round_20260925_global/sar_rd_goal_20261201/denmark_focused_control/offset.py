"""Paired spatial coverage of known GRD ship positions and nearby eligible water positions."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.spatial import cKDTree
import shapefile
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union
from shapely.prepared import prep

from reference import Grid, position

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from score_ground import xyz

DISTANCES = (750, 1250)
BEARINGS = tuple(range(0, 360, 45))
GEOD = Geod(ellps="WGS84")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def xyz_rows(lonlat):
    return np.stack([xyz(lat, lon) for lon, lat in lonlat])


def water_mask(bounds):
    """Build only polygon rings whose bounding boxes intersect the points' local rectangle."""
    xmin, ymin, xmax, ymax = bounds
    region = box(*bounds)
    pieces = []
    with shapefile.Reader(str(ROOT/"geometry_local/ne_10m_land.zip")) as reader:
        for rec in reader.iterShapes(bbox=bounds):
            points = np.asarray(rec.points)
            rings = []
            ends = list(rec.parts[1:])+[len(points)]
            for start, end in zip(rec.parts, ends):
                ring = points[start:end, :2]
                lo = ring.min(axis=0)
                hi = ring.max(axis=0)
                if hi[0]>=xmin and lo[0]<=xmax and hi[1]>=ymin and lo[1]<=ymax:
                    rings.append(ring)
            if rings:
                starts = np.cumsum([0]+[len(r) for r in rings[:-1]]).tolist()
                clipped_record = shapefile.Shape(shapeType=rec.shapeType,
                    points=np.concatenate(rings).tolist(), parts=starts)
                geom = shape(clipped_record.__geo_interface__)
                if not geom.is_valid:
                    geom = geom.buffer(0)
                pieces.append(geom.intersection(region))
    return prep(unary_union(pieces))


def calls_after_merge(records, grid, threshold, expected):
    selected = sorted((r for r in records if r[0]>=threshold), key=lambda r:-r[0])
    lonlat = grid.forward(np.asarray([[r[1], r[2]] for r in selected]))[:,:2]
    if not np.isfinite(lonlat).all():
        raise ValueError("Candidate outside annotated product")
    points = xyz_rows(lonlat)
    pairs = cKDTree(points).query_pairs(75, output_type="ndarray")
    cross = defaultdict(list)
    for left, right in pairs:
        i, j = sorted((int(left), int(right)))
        if selected[i][3]!=selected[j][3]:
            cross[i].append(j)
    keep = np.ones(len(selected), dtype=bool)
    for i in range(len(selected)):
        if keep[i]:
            keep[cross.get(i, [])] = False
    merged = int((~keep).sum())
    surviving = int(keep.sum())
    if (merged, surviving)!=(expected["cross_chart_merged"], expected["all_calls_after_cross_chart_merge"]):
        raise ValueError("Replayed 75 m cross-chart merge disagrees with the frozen primary evaluation")
    return cKDTree(points[keep]), dict(before_merge=len(selected), merged=merged, retained=surviving)


def known_broadcasts(grid, bounds, reference_30, reference_60):
    """All A/B ship types with a qualifying two-sided fix in the neighborhood of candidate controls."""
    # Only the earlier or later source report within the primary time window is needed.
    nearby = defaultdict(set)
    x0, y0, x1, y1 = bounds
    cols = ["# Timestamp", "Type of mobile", "MMSI", "Longitude", "Latitude"]
    with ZipFile(ROOT/"new_public_intake/private/aisdk-2024-04-03.zip") as archive:
        name, = [n for n in archive.namelist() if n.endswith(".csv")]
        with archive.open(name) as file:
            for df in pd.read_csv(file, usecols=cols, dtype=str, chunksize=200000, keep_default_na=False,
                                  encoding="utf-8-sig", encoding_errors="replace"):
                subset = df.loc[df["# Timestamp"].between("03/04/2024 05:23:00", "03/04/2024 05:27:00") &
                                df["Type of mobile"].isin(("Class A", "Class B")), cols]
                for t, _, vessel, x, y in subset.itertuples(index=False, name=None):
                    try:
                        lon, lat = float(x), float(y)
                    except ValueError:
                        continue
                    if vessel.isdigit() and x0-.1<=lon<=x1+.1 and y0-.1<=lat<=y1+.1:
                        stamp = datetime.strptime(t, "%d/%m/%Y %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
                        nearby[vessel].add((stamp, "ship", lon, lat))
    # Stored 30-/60-second positions are protected even if an expanded stream has a conflicting timestamp.
    points = {tuple(v) for v in reference_30+reference_60}
    valid = conflicts = 0
    for messages in nearby.values():
        rows = sorted(messages)
        if len({r[0] for r in rows})!=len(rows):
            conflicts+=1
            continue
        result = position(rows, grid, 60)
        if result is not None:
            points.add(tuple(result[1]))
            valid+=1
    return cKDTree(xyz_rows(sorted(points))), dict(bracket_seconds=60, bracketed_local_all_type_vessels=valid,
        local_time_conflict_ids_excluded=conflicts, distinct_exclusion_positions=len(points),
        main_30_positions=len(reference_30), secondary_60_positions=len(reference_60))


def summarize(original, controls, eligible):
    eligible_per_ship = eligible.sum(axis=(1,2))
    supported = eligible_per_ship>0
    ctrl_hits = (controls & eligible).sum(axis=(1,2))
    if not supported.any():
        return dict(comparable_ships=0, eligible_controls=0)
    original_rate = float(original[supported].mean())
    offset_rate = float(np.mean(ctrl_hits[supported]/eligible_per_ship[supported]))
    return dict(comparable_ships=int(supported.sum()), eligible_controls=int(eligible.sum()),
        original_positions_covered=int(original[supported].sum()), offset_positions_covered=int(ctrl_hits.sum()),
        original_coverage=original_rate, mean_within_ship_offset_coverage=offset_rate,
        paired_difference=original_rate-offset_rate, min_controls_per_ship=int(eligible_per_ship[supported].min()),
        max_controls_per_ship=int(eligible_per_ship[supported].max()))


def run():
    primary = [r[1] for r in read(HERE/"private/anonymous_30.json")]
    secondary = [r[1] for r in read(HERE/"private/anonymous_60.json")]
    grid = Grid(HERE/"private/annotation.xml")
    product = read(HERE/"source.json")
    assert product["range_pixel_spacing_m"]==product["azimuth_pixel_spacing_m"]==10
    positions = np.array(primary)
    offsets = np.asarray([[[GEOD.fwd(*p, b, r)[:2] for b in BEARINGS] for r in DISTANCES] for p in primary])
    points = np.vstack([positions, offsets.reshape(-1,2)])
    bounds = [*points.min(axis=0)-1.e-5, *points.max(axis=0)+1.e-5]
    land = water_mask(bounds)
    known, broadcast_info = known_broadcasts(grid, bounds, primary, secondary)
    on_water = np.asarray([not land.covers(Point(*p)) for p in points])
    within = np.asarray([grid.local_time(p) is not None for p in points])
    if not within[:len(primary)].all():
        raise ValueError("Primary positions no longer all map to the source image")
    dims = offsets.shape[:-1]
    centre_water = on_water[:len(primary), None, None]
    offset_water = on_water[len(primary):].reshape(dims)
    offset_inside = within[len(primary):].reshape(dims)
    off_xyz = xyz_rows(offsets.reshape(-1,2))
    far = (known.query(off_xyz)[0]>200).reshape(dims)
    eligible = centre_water & offset_water & offset_inside & far
    counts = Counter()
    for radius_i, distance in enumerate(DISTANCES):
        w = centre_water[:,0,0]
        within_image = w[:,None] & offset_inside[:,radius_i,:]
        both_water = within_image & offset_water[:,radius_i,:]
        counts[str(distance)] = dict(all=int(len(primary)*len(BEARINGS)), after_original_water=int(w.sum()*len(BEARINGS)),
            after_offset_inside=int(within_image.sum()), after_both_water=int(both_water.sum()),
            after_excluding_known_AIS=int(eligible[:,radius_i,:].sum()))
    cuts = read(HERE/"scan.json")["cuts"]
    primary_result = read(HERE/"result.json")["30"]
    records = read(HERE/"private/calls.json")
    results = {}
    for key, threshold in cuts.items():
        tree, merge = calls_after_merge(records, grid, threshold, primary_result[key])
        orig = tree.query(xyz_rows(positions))[0]<=200
        off = (tree.query(off_xyz)[0]<=200).reshape(dims)
        if len(primary)!=primary_result[key]["known_civil_references"]:
            raise ValueError("Primary reference denominator disagrees with original evaluation")
        results[key] = dict(threshold=threshold, cross_chart_75m=merge,
            all_originals_any=int(orig.sum()), both_radii=summarize(orig,off,eligible),
            **{str(r):summarize(orig,off[:,i:i+1,:],eligible[:,i:i+1,:]) for i,r in enumerate(DISTANCES)})
    output = dict(scope="post hoc focused GRD spatial diagnostic", product=product["product"], civil_bracket_s=30,
        source_pixel_spacing_m=10, association_m=200, exclusion_m=200, offset_distances_m=DISTANCES,
        true_bearings_degrees=BEARINGS, perimeter_model="WGS84 geodesics", radar_match="main score's spherical chord",
        candidate_rule="any retained call within radius; repeat coverage allowed",
        water_reference="Natural Earth 1:10 million land v5.1.1 complement", primary_ships=len(primary),
        primary_ship_positions_mapped_water=int(centre_water.sum()), AIS_exclusion=broadcast_info,
        control_eligibility=counts, results=results)
    (HERE/"offset.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__=="__main__":
    run()

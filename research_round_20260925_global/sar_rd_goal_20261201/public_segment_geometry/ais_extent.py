"""Count time-bracketed, voluntarily reporting civilian vessels inside catalog footprints."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep

from baseline import LOCAL, OUT, save

TYPES = {"Cargo", "Fishing", "Passenger", "Tanker", "Tug"}
TIME_LIMIT_S = 30
SMALL_BLOCK_CENTRE = "2024-04-03T05:24:34.962227+00:00"


def seconds(iso):
    time = datetime.fromisoformat(iso)
    return time.replace(tzinfo=timezone.utc).timestamp() if time.tzinfo is None else time.timestamp()


def collect(archive, footprint):
    tracks = defaultdict(list)
    columns = ["# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Ship type"]
    left, right = "03/04/2024 05:23:59", "03/04/2024 05:25:39"
    with ZipFile(archive) as z:
        member, = [name for name in z.namelist() if name.endswith(".csv")]
        with z.open(member) as f:
            for chunk in pd.read_csv(f, usecols=columns, dtype=str, chunksize=100000,
                                     encoding="utf-8-sig", encoding_errors="replace", keep_default_na=False):
                selected = chunk.loc[chunk["# Timestamp"].between(left, right)
                                     & chunk["Type of mobile"].isin({"Class A", "Class B"})
                                     & chunk["Ship type"].isin(TYPES), columns].copy()
                selected["# Timestamp"] = pd.to_datetime(selected["# Timestamp"], format="%d/%m/%Y %H:%M:%S", utc=True)
                for time, _, ident, lat, lon, _ in selected.itertuples(index=False, name=None):
                    try:
                        lon, lat = float(lon), float(lat)
                    except ValueError:
                        continue
                    if ident and footprint.covers(Point(lon, lat)):
                        tracks[ident].append((time.timestamp(), lon, lat))
        checksum = z.getinfo(member).CRC
    return {i: sorted(set(v)) for i, v in tracks.items()}, f"{checksum:08x}"


def bracketed_inside(tracks, footprint, time):
    hit = set()
    for ident, points in tracks.items():
        stamps = [p[0] for p in points]
        j = bisect_left(stamps, time)
        if j < len(points) and stamps[j] == time:
            lon, lat = points[j][1:]
        elif j == 0 or j == len(points):
            continue
        else:
            a, b = points[j - 1], points[j]
            if max(time - a[0], b[0] - time) > TIME_LIMIT_S:
                continue
            weight = (time - a[0]) / (b[0] - a[0])
            lon = a[1] + weight * (b[1] - a[1])
            lat = a[2] + weight * (b[2] - a[2])
        if footprint.covers(Point(lon, lat)):
            hit.add(ident)
    return hit


def main(archive, cohort):
    features = json.loads((LOCAL / "matched_bursts.geojson").read_text())["features"]
    polygons = [shape(f["geometry"]) for f in features]
    # Use a small margin on the prefilter only to retain endpoint pairs crossing a polygon boundary.
    scene_envelope = prep(unary_union(polygons).envelope.buffer(0.05))
    tracks, crc = collect(archive, scene_envelope)
    samples = {"requery_at_each_burst": tracks}
    if cohort is not None:
        pairs = json.loads(cohort.read_text())
        fixed_pairs = {i: sorted((seconds(v[0]), v[2], v[3]) for v in pair) for i, pair in enumerate(pairs)}
        assert len(fixed_pairs) == 81
        samples["fixed_pairs_at_scene_midpoint_only"] = fixed_pairs
    out = {}
    for name, data in samples.items():
        per_burst = []
        central = set()
        swaths = defaultdict(set)
        for f, polygon in zip(features, polygons):
            p = f["properties"]
            mid = (seconds(p["raw_start"]) + seconds(p["raw_end"])) / 2
            hits = bracketed_inside(data, prep(polygon), mid)
            per_burst.append(hits)
            if p["index"] not in (0, 35):
                central.update(hits)
            swaths[p["swath"]].update(hits)
        if name == "requery_at_each_burst":
            save(LOCAL / "ais_burst_counts.json", [
                dict(index=f["properties"]["index"], swath=f["properties"]["swath"],
                     usual_interior_pulse_count=f["properties"]["index"] not in (0, 35),
                     time_bracketed_civilian_candidates_in_focused_polygon=len(v))
                for f, v in zip(features, per_burst)
            ])
        out[name] = dict(
            unique_in_any_catalog_footprint_at_its_raw_midtime=len(set.union(*per_burst)),
            unique_in_34_interior_footprints_at_their_raw_midtimes=len(central),
            per_subswath_unique={k: len(v) for k, v in sorted(swaths.items())},
            nonempty_footprints=sum(bool(v) for v in per_burst),
            unique_in_first_full_focused_polygon_at_first_raw_midtime=len(per_burst[0]),
            unique_in_first_full_focused_polygon_at_159_pulse_block_midtime=len(
                bracketed_inside(data, prep(polygons[0]), seconds(SMALL_BLOCK_CENTRE))),
        )
    save(OUT / "ais_extent.json", dict(report_types=sorted(TYPES), max_each_side_seconds=TIME_LIMIT_S,
         interpolation="Linear longitude/latitude, no extrapolation. Reselect nearest reports independently for each time.",
         archive_crc32=crc, counts=out, scope="Counts use full focused-burst polygons. They do not establish exact raw aperture coverage, point labels, recall, or false-alarm density."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("midpoint_pairs", type=Path, nargs="?")
    args = parser.parse_args()
    main(args.archive, args.midpoint_pairs)

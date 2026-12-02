"""Measure independent vector shorelines at the original West Africa RD calls."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_native_window_transfer"))
import extract as native

DAYS = ("20200719", *native.DAYS)
ZONE = {"20200719": 32632, "20200724": 32631, "20200824": 32631, "20200910": 32631}
MARGIN_M = 250_000


def signed_shore(land, xy):
    import shapely

    points = shapely.points(xy)
    pieces = []
    for line in shapely.get_parts(land.boundary):
        vertices = shapely.get_coordinates(line)
        pieces.append(np.stack((vertices[:-1], vertices[1:]), axis=1))
    segments = shapely.linestrings(np.concatenate(pieces))
    tree = shapely.STRtree(segments)
    links = shapely.shortest_line(points, segments[tree.nearest(points)])
    nearest = shapely.get_point(links, 1)
    offset = np.column_stack((shapely.get_x(nearest), shapely.get_y(nearest))) - xy
    distance = np.linalg.norm(offset, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("Missing shoreline in the local extraction region")
    shapely.prepare(land)
    return np.where(shapely.covers(land, points), -distance, distance), offset


def clip_region(xy, to_geo):
    import shapely
    from shapely.ops import transform

    left, bottom = xy.min(axis=0) - MARGIN_M
    right, top = xy.max(axis=0) + MARGIN_M
    bounds = shapely.segmentize(shapely.box(left, bottom, right, top), 5000.)
    return shapely.box(*transform(to_geo, bounds).bounds)


def shorelines(earth, gshhg, to_grid, roi):
    import shapely
    import shapefile
    from shapely.ops import transform
    from make_searchable_sea import TO_DEGREES, gshhg_layer, mask_from_reader

    reader = {ext: BytesIO(earth.read(f"ne_10m_land.{ext}")) for ext in ("shp", "shx", "dbf")}
    with shapefile.Reader(**reader) as source:
        ne = mask_from_reader(source, roi)
    g1, g2, g3, g4 = [gshhg_layer(gshhg, "f", level, roi) for level in range(1, 5)]
    lakes = g2.difference(g3).union(g4)
    gs = g1.difference(lakes)

    def projected(geometry):
        repaired = shapely.make_valid(transform(to_grid, transform(TO_DEGREES, geometry)))
        return shapely.union_all([part for part in shapely.get_parts(repaired)
                                  if part.geom_type in ("Polygon", "MultiPolygon")])

    return projected(ne), projected(gs), projected(lakes), projected(g1)


def coordinates(calls, origin):
    return origin + 20. * np.column_stack((calls[:, 2] + .5, -calls[:, 1] - .5))


def candidate_geometry(data, project, day, api, inverse):
    late_origin, scene_files, _, _, read, *_ = api
    early = day in DAYS[:2]
    names = ("train", "full") if early else ("full", "sub")
    with native.load(data / "rd_masked_patch_rank" / f"{day}_patches.npz") as bank:
        calls = {name: bank[f"{name}_calls"] for name in names}
        mask = {name: bank[f"{name}_mask"] for name in names}
    if early:
        path = native.ordinary(project / scene_files[day])
        product = read(path)["product"]
        origin = native.july_origin(data, project, day, product, inverse, api)
    else:
        origin = late_origin(data, day, calls["full"])
    return calls, mask, origin


def support_margin(mask):
    yy, xx = np.indices((5, 5)) - 2
    radius = 20. * np.hypot(yy, xx)
    # Fully observed patches censor the nearest unavailable center at the next axial cell.
    return np.min(np.where(mask, 60., radius), axis=(1, 2))


def score_day(data, project, day, api, earth, gshhg):
    import shapely
    from shapely.ops import transform

    transformer = api[10]
    to_geo = transformer.from_crs(ZONE[day], 4326, always_xy=True).transform
    to_grid = transformer.from_crs(4326, ZONE[day], always_xy=True).transform
    stream, support, origin = candidate_geometry(data, project, day, api, to_geo)
    xy = {name: coordinates(calls, origin) for name, calls in stream.items()}
    roi = clip_region(np.concatenate(list(xy.values())), to_geo)
    ne, gs, inland, g1 = shorelines(earth, gshhg, to_grid, roi)
    clip = transform(to_grid, shapely.segmentize(roi.boundary, .002))
    arrays = {}
    for scope, calls in stream.items():
        pos = xy[scope]
        points = shapely.points(pos)
        assured = shapely.distance(points, clip)
        ne_dist, _ = signed_shore(ne, pos)
        gs_dist, gs_offset = signed_shore(gs, pos)
        g1_dist, _ = signed_shore(g1, pos)
        if np.any(np.maximum.reduce((np.abs(ne_dist), np.abs(gs_dist), np.abs(g1_dist))) >= assured):
            raise ValueError("The distance query could reach an artificial clipping edge")
        enclosed = shapely.covers(inland, points)
        results = dict(calls=calls, gshhg_signed_m=gs_dist, ne_signed_m=ne_dist,
                       gshhg_offset_en=gs_offset, gshhg_ocean_signed_m=g1_dist,
                       gshhg_inland_water=enclosed, rd_domain_5x5_count=support[scope].sum(axis=(1, 2)),
                       rd_domain_5x5_edge_bound_m=support_margin(support[scope]))
        arrays.update({f"{scope}_{name}": values for name, values in results.items()})
        print(day, scope, len(calls), "GSHHG land", int((gs_dist < 0).sum()),
              "NE land", int((ne_dist < 0).sum()), "GSHHG enclosed lake", int(enclosed.sum()),
              "opposite sign", int(((gs_dist < 0) != (ne_dist < 0)).sum()),
              "GSHHG shore within 120m", int((abs(gs_dist) <= 120).sum()), flush=True)
    folder = native.ordinary(data) / HERE.name
    folder.mkdir(exist_ok=True)
    pending = native.ordinary(folder) / f"{day}_coast.part"
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(pending.with_suffix(".npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--days", nargs="+", default=DAYS, choices=DAYS)
    args = parser.parse_args()
    api = native.bind(args.project)
    paths = (args.project / "geometry_local/ne_10m_land.zip", args.project / "engineering_local/gshhg-shp-2.3.7.zip")
    with ZipFile(native.ordinary(paths[0])) as earth, ZipFile(native.ordinary(paths[1])) as gshhg:
        for day in args.days:
            score_day(args.data, args.project, day, api, earth, gshhg)


if __name__ == "__main__":
    main()

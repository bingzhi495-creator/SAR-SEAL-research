"""Locate the true shoreline and remove the straight-coast area at equal distance."""

from math import pi
import struct

import numpy as np
import shapely


def flat_fraction(distance, radius):
    t = np.clip(np.asarray(distance, dtype=float) / radius, -1., 1.)
    return (np.arccos(t) - t * np.sqrt(1. - t*t)) / pi


def clipped_land(zipfile, geographic_box):
    raw = zipfile.read("GSHHS_shp/f/GSHHS_f_L1.shp")
    if struct.unpack_from(">i", raw)[0] != 9994 or struct.unpack_from("<i", raw, 32)[0] != 5:
        raise ValueError("Unexpected ordinary GSHHG polygon member")
    xmin, ymin, xmax, ymax = geographic_box.bounds
    objects = []
    offset = 100
    while offset < len(raw):
        content = offset + 8
        _, body_words = struct.unpack_from(">2i", raw, offset)
        offset = content + body_words * 2
        shape_type, = struct.unpack_from("<i", raw, content)
        if shape_type != 5 or offset > len(raw):
            raise ValueError("Invalid GSHHG Level 1 polygon record")
        lo_x, lo_y, hi_x, hi_y = struct.unpack_from("<4d", raw, content + 4)
        if lo_x > xmax or hi_x < xmin or lo_y > ymax or hi_y < ymin:
            continue
        parts, points = struct.unpack_from("<2i", raw, content + 36)
        indices = np.frombuffer(raw, dtype="<i4", offset=content+44, count=parts)
        xy = np.frombuffer(raw, dtype="<f8", offset=content+44+4*parts,
                           count=2*points).reshape(-1, 2)
        rings = np.split(xy, indices[1:])
        polygons = [shapely.intersection(shapely.make_valid(shapely.Polygon(r)), geographic_box)
                    for r in rings]
        layer = shapely.symmetric_difference_all(polygons)
        objects.extend(g for g in shapely.get_parts(layer) if g.geom_type == "Polygon" and not g.is_empty)
    if not objects:
        raise ValueError("No full-resolution GSHHG coast in intended region")
    return shapely.union_all(objects), len(raw)


def coast_distance(land, xy):
    points = shapely.points(xy)
    pieces = []
    for line in shapely.get_parts(land.boundary):
        coords = shapely.get_coordinates(line)
        pieces.append(np.stack((coords[:-1], coords[1:]), axis=1))
    segments = shapely.linestrings(np.concatenate(pieces))
    index = shapely.STRtree(segments)
    distance = shapely.distance(points, segments[index.nearest(points)])
    return np.where(shapely.covers(land, points), -distance, distance)


def enclosure(land, xy, distance, radii):
    result = np.zeros((len(xy), len(radii)))
    for j, radius in enumerate(radii):
        selected = np.flatnonzero(np.abs(distance) < radius)
        for i in selected:
            x, y = xy[i]
            patch = shapely.clip_by_rect(land, x-radius, y-radius, x+radius, y+radius)
            disk = shapely.Point(x, y).buffer(radius, quad_segs=64)
            waterline = shapely.intersection(shapely.make_valid(patch), disk).area / disk.area
            result[i, j] = waterline - flat_fraction(distance[i], radius)
    return result

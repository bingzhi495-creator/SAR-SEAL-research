"""Measure an offset wake-axis search with disjoint line segments and matched controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
FILES = ("blind.json", "results.json")
ANGLES = np.arange(64) * (360. / 64)
OFFSETS = np.arange(-640., 641., 80.)
RADII = np.r_[np.arange(320., 641., 64.), np.arange(720., 1041., 64.), np.arange(1120., 1441., 64.)]
SECTIONS = [slice(0, 6), slice(6, 12), slice(12, 18)]
TRACKS = np.array([-96., -24., 0., 24., 96.])


def vectors(degrees):
    angle = np.deg2rad(degrees)
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def perpendicular(axis):
    return np.stack((-axis[..., 1], axis[..., 0]), axis=-1)


def intersect_range(origin, axis, gradient):
    unit_rotation = abs(axis @ gradient) / np.linalg.norm(gradient)
    if unit_rotation < .5:
        return None
    return origin - ((origin @ gradient) / (axis @ gradient)) * axis


def read_lines(tree, image, valid, degrees, offsets, tolerance, oriented=True):
    directions = vectors(degrees)
    origins = perpendicular(directions)
    draw = (directions[:, None, None, :] * RADII[None, :, None, None] +
            origins[:, None, None, :] * (offsets[:, None, None, None] + TRACKS[None, None, :, None]))
    dist, ix = tree.query(draw, workers=1)
    good = ((dist <= tolerance[ix]) & valid[ix]).all(axis=-1)
    if not oriented:
        return image[ix], good
    d = image[ix]
    d0 = np.median(d[..., 1:4], axis=-1)
    taken = np.stack((np.minimum(d[..., 0] - d0, d[..., -1] - d0),
                      np.minimum(d0 - d[..., 0], d0 - d[..., -1])), axis=1)
    return taken, good


def medians(response, good):
    padded = np.where(good[:, None, :], response, np.nan)
    ret, count = [], []
    for sl in SECTIONS:
        n = good[:, sl].sum(axis=-1)
        active = n >= 4
        result = np.full(padded.shape[:2], -np.inf)
        result[active] = np.nanmedian(padded[active, :, sl], axis=-1)
        ret.append(result)
        count.append(n)
    return np.stack(ret, axis=-1), np.column_stack(count)


def select_axis(xy, image, mask):
    assert xy.shape[:2] == image.shape == mask.shape
    row, col = np.gradient(xy, axis=(0, 1))
    tolerance = .5 * np.maximum(np.linalg.norm(row + col, axis=-1), np.linalg.norm(row - col, axis=-1)) + 2.
    xy, valid, image = xy.reshape(-1, 2), mask.ravel(), image.ravel()
    valid = valid & np.isfinite(image) & (np.linalg.norm(xy, axis=1) >= 240)
    tree = cKDTree(xy)
    deg, off = [v.ravel() for v in np.meshgrid(ANGLES, OFFSETS, indexing="ij")]
    response, good = read_lines(tree, image, valid, deg, off, tolerance.ravel())
    value, support = medians(response, good)
    train = np.minimum(value[..., 0], value[..., 2])
    if not np.isfinite(train).any():
        return {"fit_available": False, "control_pass": False, "joint_test_support_counts": []}
    i, sign = np.unravel_index(int(train.argmax()), train.shape)
    c, b = float(deg[i]), float(off[i])
    probe = read_lines(tree, image, valid, np.array([c, c+90., c-90., c, c]),
                       np.array([b, b, b, b-160., b+160.]), tolerance.ravel())
    controls, okay = probe
    common = okay.all(axis=0)
    hold = SECTIONS[1]
    n = int(common[hold].sum())
    raw_n = int(okay[0,hold].sum())
    test = np.median(controls[:, sign, hold][:, common[hold]], axis=-1) if n >= 4 else None
    ratio = max(float(train[i, sign]), .25)
    accepted = bool(test is not None and ratio == train[i, sign] and test[0] >= .25
                    and np.all(test[0] - test[1:] >= .25))
    ends = []
    for section in (0, 2):
        ii, ss = np.unravel_index(int(value[..., section].argmax()), train.shape)
        ends.append(dict(degrees=float(deg[ii]), offset_m=float(off[ii]), polarity=("dark", "bright")[ss]))
    return dict(fit_available=True, control_pass=accepted, degrees=c, offset_m=b, polarity=("dark","bright")[sign],
                selected_training_db=value[i,sign,[0,2]].tolist(), training_support=support[i,[0,2]].tolist(),
                held_out_axis_support=int(raw_n), held_out_common_support=n,
                joint_test_support_counts=[int(okay[j,hold].sum()) for j in range(len(okay))],
                common_middle_test_db=test.tolist() if test is not None else None,
                fitted_independent_ends=ends)


def write(path, obj):
    body = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(body)
    return sha256(body).hexdigest()


def stage1(data):
    measured = data / "finer_measured_wake" / "private"
    for n in (1, 2, 3):
        path = measured / f"{n}.npz"
        with np.load(path, allow_pickle=False) as z:
            xy, rd, fp, slant = [z[k].astype(float) for k in ("xy", "rd", "focused", "slant_range_m")]
            mask = z["mask"]
        assert xy.shape == (128,128,2) and mask.shape == rd.shape == fp.shape == slant.shape
        assert np.isfinite(xy).all() and (fp[mask]>0).all() and (rd[mask]>0).all()
        full = np.where(mask, fp, 1.)
        full = 10 * np.log10(full)
        centre = xy.reshape(-1,2).mean(axis=0)
        x = xy - centre
        found = select_axis(x, full, mask)
        design = np.column_stack((np.ones(mask.sum()), x[mask]))
        sl = slant[mask]
        coef = np.linalg.lstsq(design, sl, rcond=None)[0]
        residual = sl - design @ coef
        found.update(dict(shared_measured_cells=int(mask.sum()), local_slant_rmse_m=float(np.std(residual)),
                          local_range_gradient_norm=float(np.linalg.norm(coef[1:])),
                          input_receipt_sha256=sha256(path.read_bytes()).hexdigest()))
        location = {}
        if found["fit_available"]:
            direction = vectors(found["degrees"])
            axis_origin = found["offset_m"] * perpendicular(direction)
            cross = intersect_range(axis_origin, direction, coef[1:])
            if cross is not None and np.linalg.norm(cross) <= 800:
                k = int(cKDTree(x.reshape(-1,2)).query(cross)[1])
                if mask.ravel()[k]:
                    location["range_intersection"] = cross
            location["perpendicular_projection"] = axis_origin
            found["axis_range_acute_angle_deg"] = float(np.degrees(np.arcsin(np.clip(
                abs(direction @ coef[1:]) / np.linalg.norm(coef[1:]),0.,1.))))
        found["range_supported"] = "range_intersection" in location
        found["location_admitted"] = found["control_pass"] and found["range_supported"]
        found["positions_hash"] = sha256(np.asarray([location[key] for key in sorted(location)],dtype="<f8").tobytes()).hexdigest()
        yield found, centre, location


def stage2(project, data, staged):
    from shapely.geometry import Point
    sys.path.insert(0, str(project / "ueikap_wake_visibility"))
    from measure import chips_from_archive
    chips, anchor = chips_from_archive(data / "channel_independent_sources")
    results = []
    used = set()
    for found, origin, loc in staged:
        point = Point(*origin)
        flow = min((c for c in chips if c["frame"].covers(point)),
                   key=lambda c: c["frame"].centroid.distance(point))
        assert flow["frame"].centroid.distance(point) < 75 and id(flow) not in used
        used.add(id(flow))
        author = np.array(anchor(flow).coords[0]) - origin
        result = dict(positions_relative_to_publisher_anchor_m={
            name:float(np.linalg.norm(p-author)) for name,p in loc.items()},
            tile_centre_distance_to_publisher_anchor_m=float(np.linalg.norm(author)),
            axis_polygon_acute_error_deg=None, mean_geometric_overlap_fraction=None)
        if found["fit_available"]:
            import shapely
            from shapely.geometry import LineString
            points = np.concatenate([np.asarray(p.exterior.coords)[:-1] for p in shapely.get_parts(flow["wake"])])
            w = points - points.mean(axis=0)
            _, _, vec = np.linalg.svd(w, full_matrices=False)
            u = vectors(found["degrees"])
            result["axis_polygon_acute_error_deg"] = float(np.rad2deg(np.arccos(np.clip(abs(vec[0] @ u),0.,1.))))
            line = loc["perpendicular_projection"] + origin
            test = LineString([line + RADII.min()*u, line + RADII.max()*u]).buffer(48.)
            result["mean_geometric_overlap_fraction"] = float(flow["wake"].intersection(test).area / flow["wake"].area)
        results.append(result)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if any((HERE/name).exists() != args.verify for name in FILES):
        cli.error("Existing experiment receipts must use --verify")
    with TemporaryDirectory(prefix="wake_axis_", dir=HERE.parent.parent) as name:
        out = Path(name)
        staged = list(stage1(args.data))
        fit = [record for record, _, _ in staged]
        lock = write(out/"blind.json", dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), measurements=fit,
            labelled_coordinates_used_to_fit=False, labels_from_publisher_curated_crops=True))
        print("Line, support decisions and geometry sealed before reading source labels.", flush=True)
        observed = stage2(args.project, args.data, staged)
        write(out/"results.json", dict(blind_lock=lock, curatorial_positive_frames=len(fit),
              new_independent_acquisitions=0, engineering_scored_area_km2=0, has_native_alarm_range=False,
              localization_admitted=sum(s["location_admitted"] for s in fit), publisher_comparisons=observed))
        for filename in FILES:
            if args.verify:
                assert (out/filename).read_bytes() == (HERE/filename).read_bytes(), filename
            else:
                (out/filename).replace(HERE/filename)


if __name__ == "__main__":
    main()

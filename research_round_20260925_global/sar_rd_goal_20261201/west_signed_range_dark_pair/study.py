"""Check signed near/far dimming on matched RD and same-observation focused power."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
OFFSETS = np.array([(i, j) for i in range(-5, 6) for j in range(-5, 6) if i*i+j*j <= 25])
CORE = np.max(abs(OFFSETS), axis=1) <= 1
POINTS = OFFSETS[:, ::-1] * [20., -20.]
NAMES = ("true_joint", "reverse_joint", "rotated_joint", "focused_true", "rd_true")
EPS = 1.e-9


def candidates_for_geometry(frame, project, day, source):
    from pyproj import Transformer
    from raster import RasterGeometry

    inverse = Transformer.from_crs(32631, 4326, always_xy=True)
    forward = Transformer.from_crs(4326, 32631, always_xy=True)
    lon, lat = inverse.transform(*frame.locations.T)
    ll = np.column_stack((lat, lon))
    source_path = source.ordinary(project / "later_acquisitions" / day / "reference.json")
    product = source.read(source_path)["product"]
    folder = project / "engineering_local" / "safe_annotations" / product
    swath_id = np.zeros(len(ll), int)
    angle = np.full(len(ll), np.nan)
    axes = np.full_like(ll, np.nan)
    clearance = np.full(len(ll), -np.inf)
    receipts = {}
    for i, swath in enumerate(("IW1", "IW2", "IW3"), start=1):
        data = source.ordinary(folder / f"{swath}.xml").read_bytes()
        root = ET.fromstring(data)
        fields = product.split("_")
        header = (root.findtext(".//adsHeader/missionId"), root.findtext(".//adsHeader/swath"),
                  root.findtext(".//adsHeader/polarisation"), int(root.findtext(".//adsHeader/absoluteOrbitNumber")))
        if header != (fields[0], swath, "VH", int(fields[7])):
            raise ValueError("Unexpected ordinary SLC annotation")
        geometry = RasterGeometry(data)
        nodes = sorted((int(n.findtext("line")), int(n.findtext("pixel")), float(n.findtext("incidenceAngle")))
                       for n in root.findall(".//geolocationGridPoint"))
        coordinates = np.asarray(nodes)[:, :2]
        actual_nodes = np.column_stack([m.ravel() for m in np.meshgrid(geometry.rows, geometry.cols, indexing="ij")])
        np.testing.assert_array_equal(coordinates, actual_nodes)
        read_angle = RegularGridInterpolator((geometry.rows, geometry.cols), np.asarray(nodes)[:, 2].reshape(
            (len(geometry.rows), len(geometry.cols))), bounds_error=False)
        rc = geometry.pixel(ll)
        dims = np.asarray(geometry.shape) - 1
        rel = rc/dims
        free = np.minimum(rel, 1.-rel).min(axis=1)
        valid = ((rc[:, 0] >= 0) & (rc[:, 0] <= dims[0]) & (rc[:, 1] >= 5) & (rc[:, 1] <= dims[1]-5)
                 & (free > clearance))
        actual = rc[valid]
        ahead, behind = (geometry.evaluate(actual+[0, d])[0] for d in (5., -5.))
        a, b = (np.column_stack(forward.transform(x[:, 1], x[:, 0])) for x in (ahead, behind))
        direction = a-b
        norm = np.linalg.norm(direction, axis=1)
        if not (np.isfinite(norm) & (norm > 0)).all():
            raise ValueError("Failed to measure increasing slant-coordinate direction")
        angle[valid] = read_angle(actual)
        axes[valid] = direction/norm[:, None]
        swath_id[valid] = i
        clearance[valid] = free[valid]
        receipts[swath] = sha256(data).hexdigest()
    return axes, angle, swath_id, receipts


def rotate_indices(offsets):
    lookup = {tuple(v): i for i, v in enumerate(offsets)}
    return np.array([[i, lookup[(-r,-c)], lookup[(-c,r)], lookup[(c,-r)]]
                     for i, (r,c) in enumerate(offsets)], dtype=int)


def signed_measure(power, observed, unit):
    quadrants = rotate_indices(OFFSETS)
    common = observed[:, quadrants].all(axis=2)
    radius = np.linalg.norm(POINTS, axis=1)
    sector = (unit@POINTS.T >= radius*np.cos(np.deg2rad(35.))) & (radius >= 20)
    all_read = common & sector
    counts = all_read.sum(axis=1)
    valid = (counts >= 8) & (observed[:, CORE].sum(axis=1) >= 8)
    score = np.full((len(power), len(NAMES)), np.nan)
    contrast = np.full((len(power), 2), np.nan)
    for row in np.flatnonzero(valid):
        values = power[row, :, quadrants[all_read[row]]]
        near_minus_far = np.median(values[:, 1, :] - values[:, 0, :], axis=0)
        rotated = np.median(values[:, 3, :] - values[:, 2, :], axis=0)
        score[row] = [near_minus_far.min(), -near_minus_far.max(), rotated.min(),
                      near_minus_far[1], near_minus_far[0]]
        central = power[row][:, CORE & observed[row]]
        contrast[row] = np.quantile(central, .90, axis=1) - np.median(values.reshape(-1, 2), axis=0)
    return score, contrast, counts


def compatible_references(frame, source):
    ref_roles = np.array([role for role, _ in frame.refs])
    ref_xyz = np.array([xyz for _, xyz in frame.refs])
    nearest = cKDTree(ref_xyz).query_ball_point(source.inverse_utm(frame.locations), 200.)
    ids = np.array([x[0] if len(x) == 1 else -1 for x in nearest])
    legal = ((ref_roles[ids] == "nonship") & (frame.roles == "explicit_nonship")
             | (ref_roles[ids] == "ship") & (frame.roles == "tp"))
    return np.where(legal, ids, -1)


def pairs(roles, identities, shore, swath, design, features, limits, region):
    candidates = np.flatnonzero(region & np.isfinite(design).all(axis=1) & np.isfinite(features).all(axis=1)
                                & (swath > 0) & (identities >= 0))
    _, first = np.unique(identities[candidates], return_index=True)
    dedup = candidates[np.sort(first)]
    ship, nonship = (dedup[roles[dedup] == k] for k in ("tp", "explicit_nonship"))
    difference = np.abs(design[ship,None] - design[nonship])
    allowable = ((difference <= limits).all(axis=2) & (shore[ship,None] == shore[nonship])
                 & (swath[ship,None] == swath[nonship]))
    dist = (difference / limits).sum(axis=2)
    a,b = linear_sum_assignment(np.where(allowable, dist, 10_000.))
    allowed = allowable[a,b]
    a,b = ship[a[allowed]], nonship[b[allowed]]
    diff = features[b] - features[a]
    effect = np.column_stack((diff, diff[:,0] - diff[:,2]))
    keys = (*NAMES, "true_minus_rotated")
    return {"role_eligible_ship":len(ship), "role_eligible_nonship":len(nonship), "pairs":len(a),
            "pair_count_by_IW":dict(Counter(str(n) for n in swath[a])),
            "median_match_abs_covariate_gaps":np.median(abs(design[b] - design[a]), axis=0).tolist() if len(a) else None,
            "nonship_minus_ship_median":dict(zip(keys, np.median(effect, axis=0).tolist())) if len(a) else None,
            "nonship_larger_strict":dict(zip(keys,(effect > EPS).sum(axis=0).tolist())),
            "ship_larger_strict":dict(zip(keys,(effect < -EPS).sum(axis=0).tolist()))}


def summarize(roles, scores, pairs_count, selected):
    ready = np.isfinite(scores).all(axis=1)
    result = {}
    for role in np.unique(roles):
        relevant = selected & (roles == role)
        seen = relevant & ready
        result[role] = {"total":int(relevant.sum()),"scored":int(seen.sum()),
                        "median_four_way_pixels":float(np.median(pairs_count[seen])) if seen.any() else None,
                        "median_scores_db":dict(zip(NAMES,np.median(scores[seen],axis=0).tolist())) if seen.any() else None,
                        "score_at_least_1dB":dict(zip(NAMES,(scores[seen] >= 1.0).sum(axis=0).tolist()))}
    return result


def run(data, project):
    sys.path[:0] = [str(project / k) for k in ("tools_local", "power_rd_projection", "")] + [
        str(PUBLIC / k) for k in ("west_recurring_nonship_removal", "west_azimuth_ambiguity", "west_grd_novelty")]
    import removal
    from raw_diagnostic import RawSampler

    source = removal.recurrence.archive
    frames, locks = removal.original_inputs(data, project)
    output = {}
    for day, frame in frames.items():
        axis, incidence, iw, annotation = candidates_for_geometry(frame, project, day, source)
        image = np.load(source.ordinary(data / "dense_later_replay" / day / "cells10.npy"),
                        mmap_mode="r", allow_pickle=False)
        sampler = RawSampler(image)
        sampled = [sampler.read(frame.candidates[:, 1:].astype(int), OFFSETS, band) for band in ("rd","focused")]
        powers, observed = np.stack([x[0] for x in sampled], axis=1), sampled[0][1]
        np.testing.assert_array_equal(observed, sampled[1][1])
        del sampler, image
        scores, contrast, matched_pixels = signed_measure(powers, observed, axis)
        path = source.ordinary(data / "coastal_working_point" / f"{day}_full_supported.npz")
        with np.load(path, allow_pickle=False) as bank:
            n = len(frame.candidates)
            np.testing.assert_array_equal(bank["coordinates"][:n], frame.candidates[:,1:])
            np.testing.assert_array_equal(bank["score"][:n], frame.candidates[:,0])
            shore = bank["band"][:n]
        ids = compatible_references(frame, source)
        design = np.column_stack((frame.candidates[:,0],contrast,incidence,matched_pixels))
        masks = {"high":np.ones(len(axis),bool),"strict":frame.candidates[:,0] >= locks["cal_strict"]}
        output[day] = {name:{"roles":summarize(frame.roles,scores,matched_pixels,mask),
            "main_match":pairs(frame.roles,ids,shore,iw,design,scores,np.array([.25,3,3,1,2]),mask),
            "wide_match":pairs(frame.roles,ids,shore,iw,design,scores,np.array([.5,6,6,2,4]),mask)}
            for name,mask in masks.items()}
        output[day]["ordinary_SLC_VH_annotation_sha256"] = annotation
        output[day]["native_subswath_rows"] = int((iw>0).sum())
    tables = [r["high"]["roles"] for r in output.values()]
    total = lambda role: sum(t.get(role, {"total":0})["total"] for t in tables)
    if (total("tp"),total("explicit_nonship"),total("unmatched")) != (136,210,420):
        raise ValueError("Historical baseline roles differ")
    return {"days":output,"original_fixed_cutoffs":locks,
            "features":list(NAMES),"matching_covariates":["raw_logit","rd_peak_to_background_dB",
            "focused_peak_to_background_dB","incidence_deg","four_way_overlap_cells"],
            "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            "raw_waveforms_or_network_reads":False,"saved_site_data_or_retrained_model":False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    result = (json.dumps(run(args.data,args.project),indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    dest = HERE/"results.json"
    if args.verify:
        if result != dest.read_bytes():
            raise ValueError("Independent re-read differs")
        (HERE/"verification.json").write_text(json.dumps({
            "byte_exact":True,"results_sha256":sha256(result).hexdigest(),
            "study_sha256":sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+"\n",encoding="utf8")
    else:
        dest.write_bytes(result)


if __name__ == "__main__":
    main()

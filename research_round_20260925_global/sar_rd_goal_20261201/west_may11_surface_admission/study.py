"""Measure 33x33 ground surfaces for the two ordinary May11 candidates."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAY = "20200511"
RADIUS, NORM, CONTEXT = 16, 10, 26
BASE = PUBLIC / "west_prejuly_operating_margin"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, result):
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


def method(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC / path)))


def offset(radius):
    return np.moveaxis(np.mgrid[-radius:radius+1, -radius:radius+1], 0, -1)


def geometry(may, roles, project, calls, roster, api):
    source, water, area, zone, origin, inverse = roles.recover_domain(project, DAY, roster)
    forward = api["transformer"].from_crs(4326, zone, always_xy=True).transform
    sea = api["transform"](forward, water)
    coarse = calls[:, None, None, 1:].astype(int) + offset(CONTEXT)
    fine_offset = np.moveaxis(np.mgrid[:2, :2], 0, -1).reshape(4, 2)
    unique, back = np.unique((2 * coarse[..., None, :] + fine_offset).reshape(-1, 2),
                             axis=0, return_inverse=True)
    points = origin + 10. * (unique[:, ::-1] + .5) * [1., -1.]
    visible = np.flatnonzero(api["shapely"].intersects_xy(sea, *points.T))
    lon, lat = inverse.transform(*points[visible].T)
    n = len(points)
    scene = may.Search(calls, visible, back.reshape(len(calls), 53, 53, 4), np.zeros((n, 2), dtype=np.int16),
                       np.full(n, -1, dtype=int), np.zeros(n, dtype=np.int16),
                       10., origin, forward, lon, lat, cKDTree(points[visible]), zone)
    return scene, area, source["product"]


def requested_members(may, project, scene, product, roster, api):
    safe = project / "engineering_local" / "safe_annotations"
    vv = project / "engineering_local" / "vv_safe"
    requests = {}
    for key in sorted(int(k) for k, value in roster.items() if value == product):
        path = may.ordinary(project / "intake_local/full_labels/train" / f"DB_OPENSAR_VD_{key}.xml")
        swath = ET.parse(path).findtext("SARData/SLCSwath")
        header = may.source_header(project, key, product, swath)
        for root in (safe, vv):
            may.ordinary(root / product / f"IW{swath}.xml")
        predicted = api["chip"].from_metadata(header, safe, (1024, 512))
        heights = predicted.expected_height()
        geo = api["chip"].from_metadata(header, safe, (heights, 512))
        if geo.searchable_polygons():
            visit = may.chart_visits(scene, geo, api)
            if visit is not None:
                params = [api["sensor"](header, folder, heights) for folder in (safe, vv)]
                requests[key] = (swath, heights, visit, params)
    if not requests:
        raise ValueError("No ordinary public chip intersects the isolated windows")
    return requests


def stream_requested(may, project, scene, request, api):
    folder = may.ordinary(project / "intake_local/range_cache/train/range_compressed_rescaled")
    size = int(may.ordinary(folder / "length.txt").read_text())
    for i in range((size + api["chunk"] - 1) // api["chunk"]):
        may.ordinary(folder / f"{i:05d}.bin")
    reader = api["snapshot"](folder)
    if reader.limit != reader.total:
        raise ValueError("Registered ordinary public archive is incomplete")
    names, pending = set(), {}
    expected = len(request) * 2
    payload_bytes = 0
    print(f"Reading the existing archive in memory for {expected} required members", flush=True)
    with api["zstandard"].ZstdDecompressor().stream_reader(reader, closefd=False) as content:
        with tarfile.open(fileobj=content, mode="r|", bufsize=2**20) as tar:
            for member in tar:
                found = may.MEMBER.fullmatch(Path(member.name).name)
                if found is None or int(found[5]) not in request:
                    continue
                mission, pol, day, swath, number = found.groups()
                chart = int(number)
                recognized_swath, rows, visit, params = request[chart]
                if day != DAY or mission != "s1b" or recognized_swath != swath:
                    raise ValueError("Public archive member disagrees with ordinary acquisition geometry")
                if (chart, pol) in names or not member.isfile() or not 0 < member.size < 16_000_000:
                    raise ValueError("Repeated or invalid requested native ordinary member")
                item = tar.extractfile(member).read()
                payload_bytes += len(item)
                raw = np.load(BytesIO(item), allow_pickle=False)
                if raw.shape != (rows, 512) or raw.dtype != np.complex64 or not np.isfinite(raw).all():
                    raise ValueError("Input shape or data differs from verified ordinary metadata")
                j = may.CHANNELS.index(pol)
                values = may.frame_amplitudes(raw, params[j], visit[2], api)
                if not np.isfinite(values).all():
                    raise ValueError("A projection produced nonfinite physical amplitude")
                names.add((chart, pol))
                if chart in pending:
                    k, first = pending.pop(chart)
                    if k == j:
                        raise ValueError("The two polarizations did not differ")
                    may.pair_readout(scene, chart, visit, (first, values) if k == 0 else (values, first))
                else:
                    pending[chart] = j, values
                print(f"Projected {len(names)}/{expected}; {reader.offset} compressed bytes scanned", flush=True)
                if len(names) == expected:
                    break
    if len(names) != expected or pending:
        raise ValueError("Incomplete ordinary members")
    return {"compressed_archive_bytes_scanned": reader.offset, "total_compressed_archive_bytes": reader.total,
            "opened_member_payload_bytes": payload_bytes, "dual_pol_members_read": len(names),
            "whole_chart_arrays_written": False}


def normalize_surface(scene, normalize):
    fine = scene.priority[scene.inverse] > 0
    values = scene.amplitude_codes[scene.inverse]
    valid = fine.all(axis=-1)
    power = np.power(10., np.where(fine[..., None], values, 0.).astype("f8") / 10.)
    db = 10 * np.log10(np.maximum(power.mean(axis=-2), 1.e-20))
    focus = slice(NORM, -NORM)
    old = slice(CONTEXT - 12, CONTEXT + 13)
    overlap = slice(RADIUS - 2, RADIUS + 3)
    centers = scene.calls[:, 1:].astype(int)
    coarse = centers[:, None, None, :] + offset(RADIUS)
    same_tile = (coarse // 512 == centers[:, None, None, :] // 512).all(axis=-1)
    window = np.empty((len(db), 2, 33, 33), dtype=np.float32)
    domain = np.empty((len(db), 33, 33), dtype=bool)
    max_diff = 0.
    for i, values in enumerate(db):
        both = []
        for ch in (0, 1):
            field, observed = normalize(values[:, :, ch], valid[i])
            current, okay = field[focus, focus], observed[focus, focus]
            window[i, ch] = np.where(okay, current, 0.)
            both.append(okay)
            legacy, earlier = normalize(values[old, old, ch], valid[i, old, old])
            expected, present = legacy[focus, focus], earlier[focus, focus]
            np.testing.assert_array_equal(okay[overlap, overlap], present)
            diff = abs(current[overlap, overlap][present] - expected[present])
            max_diff = max(max_diff, float(np.max(diff, initial=0.)))
        if not np.array_equal(*both):
            raise ValueError("VV and VH disagree about their common observation support")
        domain[i] = both[0] & same_tile[i]
    if max_diff > 2.e-5:
        raise ValueError("Widened context changed the original central 5x5")
    return window, domain, max_diff


def summarize_surface(surface, window, domain):
    support = domain.reshape(len(window), -1)
    values, read = surface.summarize(window.reshape(len(window), 2, -1), support)
    good = read["valid"]
    real, rotated = read["error_true"][good], read["error_wrong"][good]
    return {
        "centres_observed": int(domain[:, 16, 16].sum()), "complete_33_by_33_windows": int(support.all(axis=1).sum()),
        "observed_pixel_count_range": [int(support.sum(1).min()), int(support.sum(1).max())],
        "near_ring_observed_counts_sorted": sorted(support[:, surface.NEAR].sum(1).tolist()),
        "far_ring_observed_counts_sorted": sorted(support[:, surface.FAR].sum(1).tolist()),
        "accepted_real_background_surface_rows": int(good.sum()),
        "finite_background_feature_rows_on_accepted": int(np.isfinite(values[good]).all(1).sum()),
        "median_true_and_rotated_errors": [float(np.median(real)), float(np.median(rotated))] if len(real) else None,
        "real_error_lower_count": int(np.count_nonzero(real < rotated)),
    }


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / p) for p in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    may = method("west_early_extreme_rank/may_maps.py")
    roles = method("west_early_extreme_rank/may_admission.py")
    scope = method("west_prejuly_operating_margin/study.py")
    surface = method("west_ground_background_surface/study.py")
    roles.libraries(data, project)
    api = may.libraries(data, project)
    api["torch"].set_num_threads(2)
    archive = may.ordinary(data / "early_native_candidate_pool" / f"{DAY}_train.npz")
    with np.load(archive, allow_pickle=False) as arrays:
        calls, labels, nominal = arrays["calls"], arrays["is_ship"], arrays["nominal"]
    prior = load(BASE / "lock.json")
    if sha256(np.asarray(calls, dtype="<f8").tobytes()).hexdigest() != prior["ordinary_candidate_sha256"][DAY]:
        raise ValueError("Unchanged May11 candidate sequence failed verification")
    high = prior["score_thresholds"]["high"]
    use = (~labels) & (calls[:, 0] >= high) & (calls[:, 0] <= high + .25)
    if np.count_nonzero(use) != 2 or not nominal[use].all():
        raise ValueError("The registered two nominally supported candidates changed")
    roster = may.load_json(project / "intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    scene, area, acquisition = geometry(may, roles, project, calls[use], roster, api)
    request = requested_members(may, project, scene, acquisition, roster, api)
    write(output / "lock.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"), "previous_measurement_lock_sha256": digest(BASE / "lock.json"),
        "raw_high_cut": high, "eligible_known_nonship_count": 2, "output_width": 33,
        "raw_ground_context_width": 53, "ordinary_public_geometry_chart_count": len(request),
        "observed_water_area_km2": round(area, 8), "no_late_or_formal_data": True,
    })
    verified = scope.verify_roles(project, DAY, calls[use], labels[use], roles, roster)
    if verified["ellipsoidal_agreements"] != 2:
        raise ValueError("Independent reference identities changed")
    measured = stream_requested(may, project, scene, request, api)
    windows, domain, matched = normalize_surface(scene, api["normalize"])
    admission = summarize_surface(surface, windows, domain)
    write(output / "results.json", {
        "same_date_200m_spherical_and_wgs84_identity_agreements": 2, "physical_archive": measured,
        "surface": admission, "legacy_center_5x5_max_abs_standardized_difference_same_source": matched,
        "outer_normalization_support_half_width": NORM, "anonymous_aggregates_only": True,
        "new_model_trained": False, "formal_confirmation_scored": False,
    })
    print(admission, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="may_local_surface_verify_", dir=HERE) as temp:
            work = Path(temp)
            run(a.project, a.data, work)
            names = ("lock.json", "results.json")
            if any((work / n).read_bytes() != (HERE / n).read_bytes() for n in names):
                raise ValueError("Independent physical replay differs")
        write(HERE / "verification.json", {"byte_identical_independent_replay": True,
                                            "sha256": {n: digest(HERE / n) for n in (*names, "study.py")}})
    else:
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()

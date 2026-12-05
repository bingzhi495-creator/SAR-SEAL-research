"""Reassociate existing pre-July ordinary RD candidates to official truth."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
OLDER = ("20200511", "20200514", "20200706")
OTHER_DATES = ("20200508", "20200526")
RADIUS = (50., 100., 200.)
FILES = ("intake.json",)
spec = spec_from_file_location("ordinary_may_geometry", PUBLIC/"west_early_extreme_rank/may_admission.py")
may = module_from_spec(spec)
spec.loader.exec_module(may)


def summary(x):
    return None if not len(x) else [float(x.min()), float(np.median(x)), float(x.max())]


def ready(path):
    try:
        may.ordinary(path)
    except FileNotFoundError:
        return "ordinary_file_missing"
    except ValueError:
        return "outside_ordinary_input_guard"
    return "ordinary_path_available"


def write(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
                    + "\n", encoding="utf8", newline="\n")


def read_channels(data, project, day, branch, chart_products, product, reference):
    released_vv = data/"early_native_candidate_pool/vv"/day
    charts = {int(key) for key, source in chart_products.items() if source == product}
    count = dict(files=0, finite_checked_center_samples=0, files_with_nonzero_checked_center_sample=0)
    shapes = set()
    for file in sorted(may.ordinary(released_vv).glob("*.npy")):
        assert int(file.stem) in charts
        z = np.load(may.ordinary(file), mmap_mode="r", allow_pickle=False)
        assert z.dtype == np.complex64 and z.ndim == 2 and z.shape[1] == 512
        # Header validation plus fixed interior verification, not full-array radiometry.
        center = z[z.shape[0]//2-2:z.shape[0]//2+2, 240:272]
        assert np.isfinite(center).all()
        count["files"] += 1
        count["finite_checked_center_samples"] += center.size
        count["files_with_nonzero_checked_center_sample"] += int(np.any(center != 0))
        shapes.add(z.shape[0])
    assert count["files"] <= reference["native_vv_arrays"]
    record = dict(count, historically_restored=reference["native_vv_arrays"],
                  rows_range=([min(shapes), max(shapes)] if shapes else None))
    signal = project / "third_development_signal" / branch
    expected = data/"early_native_candidate_pool"
    return dict(source_product_chart_count=len(charts), ordinary_vv=record,
                availability=dict(
                    complete_blind_candidate_array=ready(expected / f"{day}_blind.npz"),
                    current_dualpol_projection_directory=ready(data/"dense_polar_channels"/day),
                    ordinary_vh_parallel_release_directory=ready(expected/"vh"/day),
                    documented_vh_excerpt=ready(signal/"private"/"native"),
                    documented_vh_power_projection=ready(signal/"private"/"images"),
                    documented_vv_power_projection=ready(project/"early_dual_inputs"/"private"/"extra"/day/"vv"),
                    comparable_retained_may_5x5_cache=ready(data/"west_early_extreme_rank"/f"{day}_patches.npz"),
                ))


def truth_match(calls, labels, events, inverse, origin):
    from pyproj import Geod
    from score_ground import xyz

    xy = origin + 20. * (calls[:, [2, 1]] + .5) * [1., -1.]
    lon, lat = inverse.transform(*xy.T)
    ref_xyz = np.stack([pos for _, pos in events])
    points = np.stack([xyz(y, x) for x, y in zip(lon, lat, strict=True)])
    distances, refs = cKDTree(ref_xyz).query(points, k=2)
    closest = refs[:, 0]
    assert (distances[:, 0] <= 200.).all() and (distances[:, 1] > 200.).all()
    assert len(np.unique(closest)) == len(calls)
    kinds = np.array([events[idx][0] for idx in closest])
    assert np.isin(kinds, ("ship", "nonship")).all() and np.array_equal(labels, kinds == "ship")
    rx, ry, rz = ref_xyz.T
    ref_lon = np.rad2deg(np.arctan2(ry, rx))
    ref_lat = np.rad2deg(np.arctan2(rz, np.hypot(rx, ry)))
    n, m = len(calls), len(events)
    _, _, meters = Geod(ellps="WGS84").inv(
        np.broadcast_to(lon[:, None], (n, m)), np.broadcast_to(lat[:, None], (n, m)),
        np.broadcast_to(ref_lon, (n, m)), np.broadcast_to(ref_lat, (n, m)))
    check = (meters <= 200.).sum(axis=1) == 1
    check &= meters[np.arange(n), closest] <= 200.
    radii = {}
    for r in RADIUS:
        spheres = distances[:, 0] <= r
        ellipsoids = meters[np.arange(n), closest] <= r
        radii[str(int(r))] = dict(
            by_great_circle={str(k): int(((kinds == k) & spheres).sum()) for k in ("ship", "nonship")},
            by_wgs84={str(k): int(((kinds == k) & ellipsoids).sum()) for k in ("ship", "nonship")})
    return dict(
        spherical_unique=len(calls), distinct_reference_identities=len(np.unique(closest)),
        wgs84_unique_with_same_identity=int(check.sum()), radii=radii,
        selected_wgs84_metres=summary(meters[np.arange(n), closest])), lon, lat


def run(project, data, output):
    may.libraries(data, project)
    from shapely import intersects_xy
    chart_products = may.read(project/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    indexed_counts = Counter(product.split("_")[5][:8] for product in chart_products.values())
    baseline = may.read(PUBLIC/"west_rd_signed_union/lock.json")
    inherited_cut = baseline["baseline_high"]
    archived = PUBLIC/"early_native_candidate_pool"
    vv_records = may.read(archived/"restore_vv_summary.json")["date_totals"]
    prior_geography = may.read(PUBLIC/"early_raw_training_inventory/results.json")["dates"]
    complete = {}
    for day in OLDER:
        branch = Path() if day == OLDER[0] else Path("additional")/day
        with patch.object(may, "DAYS", (OLDER[0], OLDER[1] if day == OLDER[0] else day)):
            record, sea, area, zone, origin, inverse = may.recover_domain(project, day, chart_products)
        events, coverage = may.references(project, record, sea)
        coverage = dict(coverage)
        assert coverage == prior_geography[day]["eligible_references_in_prior_physical_sea"]["ne"]
        authorized = may.ordinary(data/"early_native_candidate_pool"/f"{day}_train.npz")
        previous = may.read(archived/f"admission_{day}.json")
        legacy_blind = may.read(archived/f"blind_{day}.json")
        with np.load(authorized, allow_pickle=False) as source:
            calls = source["calls"]
            role = source["is_ship"]
            phase = source["features"]
            nominal = source["nominal"]
        assert calls.shape == (len(role), 3) and phase.shape == (len(role), 4)
        assert np.isfinite(calls).all() and np.isfinite(phase).all()
        assert role.dtype == nominal.dtype == np.bool_
        assert (np.diff(calls[:, 0]) <= 0.).all() and (calls[:, 0] >= previous["threshold"]).all()
        assert np.array_equal(calls[:, 1:], calls[:, 1:].astype(int))
        known, lon, lat = truth_match(calls, role, events, inverse, origin)
        assert intersects_xy(sea, lon, lat).all()
        assert known["wgs84_unique_with_same_identity"] == len(calls)
        fractions = {}
        for tag, mask in (("ship", role), ("explicit_nonship", ~role)):
            score = calls[mask, 0]
            n = int(mask.sum())
            assert previous["admitted_roles"][tag] == n
            assert previous["nominal_admitted_roles"][tag] == int(nominal[mask].sum())
            fractions[tag] = dict(
                retained=n, with_nominal_256=int(nominal[mask].sum()),
                cnn_logit_min_median_max=summary(score),
                raw_cnn_score_below_original_raw_high=int((score < previous["threshold"]).sum()),
                raw_cnn_score_below_current_inherited_threshold_numeric_only=int((score < inherited_cut).sum()),
                raw_cnn_score_between_current_inherited_threshold_minus_one_and_threshold_numeric_only=
                    int(((score >= inherited_cut-1.) & (score < inherited_cut)).sum()),
                prior_phase_columns_with_nonzero_variation=int((np.ptp(phase[mask], axis=0) > 0).sum()))
        measured = read_channels(data, project, day, branch, chart_products, record["product"], vv_records[day])
        complete[day] = dict(
            true_public_roles_in_measured_original_sea=coverage,
            held_legacy_labels=fractions, distances=known,
            inside_sea_geometric_km2=area, zone=zone, old_locked_raw_high=previous["threshold"],
            current_inherited_score_not_reconstructed=True, phase_payload_columns=phase.shape[1],
            candidate_scores_prior_high_selection=True,
            public_archive_path_checks=measured,
            historic_ungated_blind_count=legacy_blind["sealed_blind_candidates"],
            historic_ungated_actual_cells=legacy_blind["covered_cells_20m"],
            historic_high_candidate_count=previous["candidates_above_threshold"],
            visible_nonships_absent_from_original_retained_supervision=coverage["nonship"]-fractions["explicit_nonship"]["retained"],
            independently_read_entire_ungated_pool=False)
        print(day, "verified references", coverage, "retained", previous["admitted_roles"],
              "raw numeric low nonships", fractions["explicit_nonship"][
                  "raw_cnn_score_below_current_inherited_threshold_numeric_only"], flush=True)
    assert sum(d["distances"]["spherical_unique"] for d in complete.values()) == 196
    write(output/"intake.json", dict(
        older=complete, labelled_admission_dates=OLDER, unregistered_tentative_dates={
            d: dict(strong_verified_early_manifest_date=False,
                    ordinary_opensar_2020_training_chart_index_records=indexed_counts[d]) for d in OTHER_DATES},
        current_inherited_high_threshold_for_numerical_screen=inherited_cut,
        comparable_current_signed_pool_missing=True, training_new_heads=False,
        calibration_or_late_references_read=False, formal_confirmation_scored=False,
        protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE / f).exists() for f in FILES):
        raise FileExistsError("Keep the original chronological admission receipt")
    with TemporaryDirectory(prefix="prejuly_admission_", dir=HERE) as out:
        stage = Path(out)
        run(args.project, args.data, stage)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (stage/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent intake differs in {name}")
                hashes[name] = sha256(payload).hexdigest()
            write(HERE/"verification.json",
                  dict(byte_exact=hashes, formal_confirmation_scored=False, newly_trained=False))
        else:
            for name in FILES:
                (stage/name).replace(HERE/name)

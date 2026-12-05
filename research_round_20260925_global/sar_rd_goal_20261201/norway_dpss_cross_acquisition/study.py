"""Check Danish DPSS windows on independently acquired Norwegian RD observations."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage
from scipy.fft import fft, fftshift
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GROUPS = (30, 33)
ARMS = ("hann", "dpss_first", "dpss_two")
RADII = (120, 200, 240)
FILES = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")


def digest(value):
    return sha256(value).hexdigest()


def modules(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    os.environ["SAR_RD_DATA_ROOT"] = str(data)
    sys.path[:0] = [str(PUBLIC / "norway_aperture_compare"), str(project / "tools_local")]


def ground_parts(g, old, original, packet, t, orbit, geometry, register):
    _, water, _ = original.geometry(g)
    transform = original.Transformer.from_crs(4978, 3035, always_xy=True)
    parts = {}
    annotation = {xml.parent.name[-4:]: xml for xml in original.annotations()}
    for index, part in enumerate(register["groups"][str(g)]["parts"]):
        suffix = part["part"]
        xml = annotation[suffix]
        cached = old.CACHE / str(g) / f"sea_{suffix}.npz"
        with np.load(cached, allow_pickle=False) as saved:
            valid, core, xy = (saved[key] for key in ("mask", "core", "xy"))
        assert core.sum() == part["searched_cells"]
        good, xyz, _, _, _ = original.subsample(xml, water, lambda r, c: np.ones((len(r), len(c))))
        assert valid.shape == good.shape and np.all(~valid | good)
        xyz = xyz[:, valid[good]]
        restored_xy = np.stack(transform.transform(*xyz.mean(axis=0).T)[:2], axis=1)
        restored_error = float(np.max(abs(xy - restored_xy)))
        if restored_error > 1.e-7:
            raise ValueError(f"Search grid differs from its cache by {restored_error} metres.")
        params = original.prescription(packet, xml)
        coords = xyz.reshape(-1, 3)
        f, rc = np.empty((len(coords), len(t))), np.empty((len(coords), len(t)))
        p = packet[0]
        for low in range(0, len(coords), 384):
            rows = slice(low, low + 384)
            tau, f[rows] = geometry(coords[rows], t, p["rank"] * p["pri"] + p["swst"],
                                    orbit, params["carrier_hz"])
            rc[rows] = (tau - params["physical_range_origin_s"]) * params["fs"]
        parts[suffix] = dict(index=index, valid=valid, core=core, xy=xy, freq=f, rangecol=rc,
                             grid_restore_error_m=restored_error,
                             four_subpoints=xyz.shape[:2],
                             projected=np.empty((len(ARMS), len(coords), len(t))))
    return parts


def spectrum(rc, start, taper):
    windowed = rc[start:start + len(taper)] * taper[:, None]
    transformed = fftshift(fft(windowed, axis=0), axes=0)
    return (transformed.real**2 + transformed.imag**2) / float(np.sum(taper.astype(float)**2))


def evaluate_group(g, project, data, register, peak_rows, tapers, models):
    from maps import original
    from projector import geometry, sample_rows
    from scan_maps import cnn, ring_sum, score_grid
    from spectra import LOCAL, old, measured_range_compression

    quality = read(PUBLIC / "norway_rd_search" / f"signal_{g}.json")
    raw = old.CACHE / str(g) / "chunks"
    objects = list(raw.glob("*.zst"))
    archive_bytes = sum(path.stat().st_size for path in objects)
    assert (len(objects), archive_bytes) == (quality["chunks"], quality["compressed_bytes"])
    rc, packet = measured_range_compression(g)
    starts = np.arange(0, len(rc) - 127, 16)
    clock = read(LOCAL / f"clock_{g}.json")
    centers = np.asarray(clock["centres_s"])
    prior_clock = read(old.CACHE / str(g) / "clock.json")
    assert len(starts) == len(centers) == 81 and len(rc) == 1409
    np.testing.assert_array_equal(prior_clock["centres_s"][2:-2], centers)
    pri = clock["pri_s"]
    calibration, orbit = original.orbit()
    old_calibration = read(PUBLIC / "norway_rd_search" / "geometry.json")
    assert calibration == old_calibration["precise_orbit"]
    parts = ground_parts(g, old, original, packet, centers, orbit, geometry, register)
    expected = np.load(LOCAL / f"p128_{g}.npy", mmap_mode="r", allow_pickle=False)
    assert expected.shape == (81, 128, rc.shape[1])
    hann_hash = sha256()
    wins = np.hanning(128).astype(np.float32), *tapers
    for j, start in enumerate(starts):
        h, a, b = (spectrum(rc, start, taper) for taper in wins)
        np.testing.assert_array_equal(h, expected[j])
        hann_hash.update(h.astype("<f4", copy=False).tobytes())
        powers = h, a, (a + b) / 2
        for part in parts.values():
            f, col = part["freq"][:, j:j+1], part["rangecol"][:, j:j+1]
            valid = (col >= 0) & (col < rc.shape[1] - 1)
            assert valid.all()
            for k, values in enumerate(powers):
                part["projected"][k, :, j] = sample_rows(values[None], f, col, valid, pri)
    max_ground_relative = 0.
    exact_ground_cells = 0
    for suffix, part in parts.items():
        valid, core, xy = part["valid"], part["core"], part["xy"]
        projected = (part["projected"].sum(axis=2) / 81).reshape(3, *part["four_subpoints"]).mean(axis=1)
        with np.load(LOCAL / f"water_{g}_{suffix}.npz", allow_pickle=False) as grid:
            previous = grid["common128"][valid]
        err = float(np.max(abs(projected[0] - previous) / previous))
        max_ground_relative = max(max_ground_relative, err)
        exact_ground_cells += int(np.count_nonzero(projected[0] == previous))
        assert err <= 1.e-13
        # Retain the original exact numeric grid for the baseline score replay if
        # the summed dot products differ only in floating-point rounding.
        projected[0] = previous
        coords = np.full((*valid.shape, 2), np.nan)
        coords[valid] = xy
        rings = ring_sum(valid.astype("i4"))
        for arm, values in zip(ARMS, projected):
            if not core.any():
                continue
            image = np.full(valid.shape, np.nan)
            image[valid] = values
            for model, scored in (("contrast", score_grid(image, valid, core, rings)),
                                  ("source_cnn", cnn(image, core, models))):
                key = f"{model}_{arm}"
                keep = core & (scored == ndimage.maximum_filter(scored, size=3, mode="constant", cval=-np.inf))
                if model == "contrast":
                    keep &= scored > 0
                peak_rows[key].extend((key, float(scored[r, c]), g, part["index"], int(r), int(c), *coords[r, c])
                                      for r, c in zip(*np.nonzero(keep), strict=True))
    print(f"Group {g}: 81 Hann periodograms reproduced and all three maps projected.", flush=True)
    return dict(compressed_objects=len(objects), compressed_waveform_bytes=archive_bytes,
                measured_pulses=len(packet), range_columns=rc.shape[1], full_128_windows=len(starts),
                hann_float32_waveform_power_sha256=hann_hash.hexdigest(), hann_frames_exact=81,
                hann_ground_power_max_relative_difference=max_ground_relative,
                grid_restore_max_error_m=max(p["grid_restore_error_m"] for p in parts.values()),
                exact_grid_cells=exact_ground_cells, grid_cells=sum(p["valid"].sum().item() for p in parts.values()),
                core_cells=sum(p["core"].sum().item() for p in parts.values()))


def freeze(project, data, output):
    import torch
    from scan_maps import get_network, prior, suppress
    from spectra import LOCAL

    torch.set_num_threads(2)
    tapers, eigenvalues = dpss(128, 1.5, Kmax=2, return_ratios=True)
    np.testing.assert_allclose(tapers @ tapers.T, np.eye(2), atol=1e-12)
    tapers = tapers.astype(np.float32)
    register = read(PUBLIC / "norway_rd_search" / "blind.json")
    baseline = read(PUBLIC / "norway_aperture_compare" / "blind.json")
    old_lock = LOCAL / "blind.npz"
    assert baseline["candidate_sha256"] == digest(old_lock.read_bytes()) and not baseline["read_broadcast"]
    assert abs(register["union_km2"] - 641.604291096447) < 1e-8
    assert register["union_km2"] == baseline["area_km2"]
    models = [get_network("sea_background", s) for s in prior.SEEDS]
    cutoff = read(PUBLIC / "coarse_sea_training" / "blind.json")["source_only_thresholds"]["sea_background"]
    peaks = defaultdict(list)
    groups = {g: evaluate_group(g, project, data, register, peaks, tapers, models) for g in GROUPS}
    assert sum(v["core_cells"] for v in groups.values()) == baseline["core_grid_count"] == 46522
    arrays, methods = {}, {}
    with np.load(old_lock, allow_pickle=False) as existing:
        for key, rows in peaks.items():
            ordered = suppress(rows)
            threshold = 4 if key.startswith("contrast_") else cutoff
            takes = dict(low=ordered[:6], medium=ordered[:32],
                         threshold=[row for row in ordered if row[1] >= threshold])
            methods[key] = dict(local_peaks=len(rows), after_nms=len(ordered), cutoff=threshold, settings={})
            for setting, selection in takes.items():
                distinct = np.asarray([(row[2], row[1], *row[-2:]) for row in selection]).reshape(-1, 4)
                if key.endswith("_hann"):
                    original_key = key.replace("_hann", "_common128") + "__" + setting
                    np.testing.assert_array_equal(distinct, existing[original_key])
                arrays[key + "__" + setting] = distinct
                methods[key]["settings"][setting] = dict(alarms=len(distinct), sha256=digest(distinct.astype("<f8").tobytes()))
    lock = dict(area_km2=register["union_km2"], groups=groups, methods=methods, nav_ais_unread=True,
                dpss_nw=1.5, dpss_eigenvalues=eigenvalues.tolist(), nms_m=240, radii_m=RADII,
                old_six_hann_alarms_exact=True,
                protocol_sha256=digest((HERE / "PROTOCOL_ZH.md").read_bytes()), formal_confirmation_scored=False)
    save(output / "lock.json", lock)
    print("Six original Hann alarm lists reproduced. All three arms locked before AIS.", flush=True)
    return arrays, lock


def associate_locked(project, data, arrays, lock, output):
    from shapely.ops import unary_union
    sys.path.insert(0, str(PUBLIC / "norway_focused_cnn"))
    from extended_reference import fetch
    from associate import associate

    approved = data / "norway_focused_cnn" / "full_audited_water_reference" / "historical_vertices.json"
    assert approved.is_file() and not approved.is_symlink()
    references, domains, _ = fetch(project, data)
    assert len(references) == 4
    assert abs(unary_union(list(domains.values())).area / 1e6 - lock["area_km2"]) < 1.e-8
    original = read(PUBLIC / "norway_aperture_compare" / "results.json")["matched"]
    groups = {}
    for key, rows in arrays.items():
        points = rows[:, [0, 2, 3]]
        hits = {radius: len(associate(points, references, radius)[0]) for radius in RADII}
        if "_hann__" in key:
            old = original[key.replace("_hann__", "_common128__")]
            assert len(rows) == old["reported"] and all(hits[d] == old["full"][str(d)]["hits"] for d in RADII)
        nearest = []
        for places in references.values():
            near = [float(distance) for g, loc in places.items()
                    for distance in np.linalg.norm(points[points[:, 0] == g, 1:] - loc, axis=1)]
            nearest.append(min(near, default=None))
        groups[key] = dict(alarms=len(rows), matches=hits,
                           unassociated_identity_unknown={d: len(rows)-hits[d] for d in RADII},
                           sorted_nearest_reference_distance_m=sorted(nearest, key=lambda x: (x is None, x or 0.)))
    save(output / "results.json", dict(arms=groups, unique_references=4, independently_acquired_from_danish=True,
                                       complete_reference_truth=False, formal_confirmation_scored=False,
                                       old_six_hann_associations_exact=True,
                                       lock_sha256=digest((output / "lock.json").read_bytes())))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Anonymous DPSS results already exist.")
    modules(args.project, args.data)
    with TemporaryDirectory(prefix="norway_dpss_", dir=HERE) as scratch:
        output = Path(scratch)
        arrays, lock = freeze(args.project, args.data, output)
        associate_locked(args.project, args.data, arrays, lock, output)
        if args.verify:
            fingerprints = {}
            for name in FILES:
                fresh = (output / name).read_bytes()
                if fresh != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}.")
                fingerprints[name] = digest(fresh)
            save(HERE / "verification.json", dict(byte_exact=fingerprints, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)


if __name__ == "__main__":
    main()

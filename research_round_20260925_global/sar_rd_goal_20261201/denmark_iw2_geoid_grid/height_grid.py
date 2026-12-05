"""Compare fixed height projections on two historic public Danish native RD apertures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import unary_union
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
BASE_PATH = HERE.parent / "denmark_iw2_multitaper"
SPEC = spec_from_file_location("rd_multitaper_base", BASE_PATH / "study.py")
base = module_from_spec(SPEC)
SPEC.loader.exec_module(base)
GRID_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"


def project_centers(lon, lat, geoid):
    if not np.isfinite(geoid).all():
        raise ValueError("EGM96 coverage required at every search node")
    return {
        "ellipsoid_zero": base.geo.xyz(lon, lat),
        "geoid": base.geo.xyz(lon, lat, height=geoid),
        "opposite": base.geo.xyz(lon, lat, height=-geoid),
    }


def spread(numbers):
    return dict(minimum=float(np.min(numbers)), median=float(np.median(numbers)),
                maximum=float(np.max(numbers)))


def projection(number, native, source, receipts, transformer, historical, tapers):
    if number == 30:
        grid_path = base.group30.GRID
        epoch = base.src.EPOCH.timestamp() + float(np.mean(native["time"][[0, -1]]))
    else:
        grid_path = base.FOCUSED / "grid500_common_minus6.json"
        epoch = base.T
    points, digest = base.grids(grid_path, parent_count=24 if number == 30 else 18)
    waveform = [item for item in receipts if item["data_class"] == "echo"]
    if (digest != historical["grid_sha256"]
            or [item["sha256"] for item in waveform] != historical["waveform_sha256"]
            or sum(item["bytes"] for item in waveform) != historical["waveform_bytes"]):
        raise ValueError("Changed grid or waveform since the registered spectrum comparison")

    ground = np.stack(base.GROUND.transform(*points.T), axis=-1)
    lon, lat = base.GPS.transform(*points.T)
    _, _, geoid = transformer.transform(lon, lat, np.zeros(len(lon)), errcheck=True)
    window, rc = base.aperture(number, native, source)
    tx = window["tx_time"]
    centered = tx - np.mean(tx)
    dt = np.dot(centered, centered)
    spacing = base.geo.C / (2 * base.geo.FS)
    bin_width = window["prf"] / len(rc)
    spectra = {
        "hann": base.power_spectrum(rc, np.hanning(len(rc))),
        "dpss_two": sum(base.power_spectrum(rc, taper) for taper in tapers) / 2,
    }

    summaries = {}
    alarms = {}
    original_range = original_hz = None
    for label, xyz in project_centers(lon, lat, geoid).items():
        path, _ = base.geo.two_way(source["orbit"], xyz, tx)
        distance = np.mean(path, axis=1)
        hz = (-2 * source["carrier"] / base.geo.C) * ((path @ centered) / dt)
        if original_range is None:
            original_range, original_hz = distance, hz
        scores_by_spectrum = {}
        for spectrum, power in spectra.items():
            ids, scores, supported = base.rd_peak_scores(
                power, hz, distance, 1 / window["prf"], window["nominal_r0"], spacing
            )
            if supported != len(points):
                raise ValueError("The common fully measured range support changed")
            selected = base.suppress(points, ground, ids, scores)
            score_digest = sha256(
                np.asarray(selected, dtype="<i4").tobytes() + ids.astype("<i4").tobytes()
                + scores.astype("<f8").tobytes()
            ).hexdigest()
            scores_by_spectrum[spectrum] = dict(
                passing_cells=len(ids), retained_reports=len(selected),
                capped_reports=min(historical["shared_original_cap"], len(selected)),
                score_sha256=score_digest,
            )
            if label == "ellipsoid_zero" and scores_by_spectrum[spectrum] != historical["arms"][spectrum]:
                raise ValueError("Historical zero-height spectrum failed score reproduction")
            alarms[f"{label}/{spectrum}"] = ground[selected]
        summaries[label] = dict(range_bin_shift=spread((distance - original_range) / spacing),
                                doppler_bin_shift=spread((hz - original_hz) / bin_width),
                                spectra=scores_by_spectrum)

    region = unary_union([box(x - 250, y - 250, x + 250, y + 250)
                          for x, y in base.plain(grid_path)["centers_6933"]])
    summary = dict(support_cells=len(points), grid_sha256=digest, support_km2=region.area / 1e6,
                   historical_alarm_cap=historical["shared_original_cap"],
                   waveform_blocks=len(waveform), waveform_bytes=historical["waveform_bytes"],
                   range_sample_spacing_m=spacing, doppler_bin_width_hz=bin_width,
                   geoid_undulation_m=spread(geoid), variants=summaries)
    return summary, alarms, region, epoch


def run(archive, output):
    historical = base.plain(BASE_PATH / "lock.json")["groups"]
    tapers = dpss(64, 1.5, Kmax=2)
    with ThreadPoolExecutor(max_workers=4) as pool:
        calibration = pool.submit(base.production)
        first = pool.submit(base.group, 30, base.group30.META)
        second = pool.submit(base.group)
        geoid = pool.submit(base.src.read, GRID_URL, 4_000_000)
        source = calibration.result()
        waves = {30: first.result(), 33: second.result()}
        grid, geoid_receipt = geoid.result()

    registered = base.plain(base.group30.REGISTERED)["receipts"]
    verified = {(item["url"], item["bytes"]): item["sha256"] for item in registered}
    for item in source["receipts"] + waves[33][2]:
        if verified.get((item["url"], item["bytes"])) != item["sha256"]:
            raise ValueError("Changed qualified calibration or group 33 waveform")

    staged = {}
    with TemporaryDirectory(prefix="rd_dk_egm96_", dir=output) as temp:
        grid_path = Path(temp).resolve() / "egm96.tif"
        grid_path.write_bytes(grid)
        transformer = Transformer.from_pipeline(f"+proj=vgridshift +grids={grid_path.as_posix()} +multiplier=1")
        for number, (native, _, receipts) in waves.items():
            staged[number] = projection(number, native, source, receipts, transformer,
                                        historical[str(number)], tapers)
        del transformer

    lock_path = output / "lock.json"
    base.save(lock_path, dict(groups={number: g[0] for number, g in staged.items()},
                              grid=geoid_receipt, calibration=source["receipts"],
                              protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                              ais_unread_at_lock=True, evaluation_radii_m=base.RADII))
    print("Verified both historical spectra. Frozen height candidates before AIS.", flush=True)
    paired = {}
    for number, (fields, arms, region, epoch) in staged.items():
        reference, crc = base.reference(number, archive, region, epoch)
        cap = fields["historical_alarm_cap"]
        paired[number] = dict(reference_count=1, ais_csv_crc32=crc,
                              arms={name: dict(all_threshold_reports=base.match(xy, reference),
                                               cap=base.match(xy[:cap], reference))
                                    for name, xy in arms.items()})
        print(f"Group {number}: verified one historical reference.", flush=True)
    base.save(output / "results.json", dict(groups=paired, independent_acquisitions=1,
                                           lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                                           complete_ship_truth=False, formal_engineering_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-archive", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    run(options.official_archive, options.output)

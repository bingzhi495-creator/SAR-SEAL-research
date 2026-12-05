"""Range-compress the exact Swansea native IW2 interval and read fixed berth controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
from scipy.signal import fftconvolve


HERE = Path(__file__).resolve().parent
COLUMNS = (10, 11, 12, 13, 14)
GRID_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"
GRID_SHA = "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d"


def load(name, directory, filename):
    module_path = HERE.parent / directory / filename
    spec = spec_from_file_location(name, module_path)
    module = module_from_spec(spec)
    with patch.object(sys, "path", [str(module_path.parent), *sys.path]):
        spec.loader.exec_module(module)
    return module


def compress(iq, template):
    iq = np.asarray(iq, dtype=np.complex128)
    template = np.asarray(template, dtype=np.complex128)
    if iq.ndim != 2 or iq.shape[0] != 64 or template.ndim != 1 or not 0 < len(template) <= iq.shape[1]:
        raise ValueError("Expected 64 pulses and complete measured support for one reference chirp")
    rc = fftconvolve(iq, template[None, ::-1].conj(), axes=1, mode="valid")
    scale = np.max(np.abs(rc))
    if not np.isfinite(rc).all() or scale <= 0:
        raise ValueError("No finite nonzero compressed measurement")
    probes = np.linspace(0, rc.shape[1] - 1, 5, dtype=int)
    direct_error = max(abs(np.vdot(template, iq[row, col:col + len(template)]) - rc[row, col])
                       for row in (0, 17, 31, 63) for col in probes) / scale
    tapered = rc * np.hanning(len(rc))[:, None]
    rd = np.fft.fftshift(np.fft.fft(tapered, axis=0, norm="ortho"), axes=0)
    energy = np.sum(abs(tapered) ** 2)
    parseval = abs(np.sum(abs(rd) ** 2) - energy) / energy
    if not np.isfinite(rd).all() or direct_error > 1e-11 or not np.isfinite(parseval) or parseval > 1e-11:
        raise ValueError("Measured range/Doppler transform failed its numerical checks")
    return rc, rd, dict(direct_time_relative_error=float(direct_error), direct_inner_products=20,
                        relative_parseval_error=float(parseval))


def production(source):
    manifest, manifest_receipt = source.read(source.GRD + "manifest.safe", 28_000)
    lineage = {node.get("role"): node.get("name").rsplit("/", 1)[-1]
               for node in source.xml_bytes(manifest).findall(".//resource")
               if node.get("role") in {*source.AUX, "Level-0 Product"}}
    if (lineage.get("Level-0 Product") != source.RAW
            or any(lineage.get(key) != item[0] + ".SAFE" for key, item in source.AUX.items())):
        raise ValueError("Wrong lineage for Swansea IW2")
    with ThreadPoolExecutor(max_workers=4) as pool:
        annotation = pool.submit(source.read, source.GRD + "annotation/iw-vv.xml", 1_900_000)
        orbit = pool.submit(source.orbit)
        timing_job = pool.submit(source.open_aux, ("AUX_INS", source.AUX["AUX_INS"]))
        annot, annotation_receipt = annotation.result()
        precise, orbit_receipt = orbit.result()
        _, ins, ins_receipt = timing_job.result()
    grd = source.xml_bytes(annot)
    header = grd.find("adsHeader")
    if tuple(header.findtext(key) for key in ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")) != (
            "S1A", "35525", "272206", "VV"):
        raise ValueError("Unexpected annotation header")
    timing, = [node for node in ins.iter("internalCalibrationParams")
               if node.findtext("swath") == "IW2" and node.findtext("polarisation") == "VV"]
    replica, = [node.find("referenceReplica") for node in grd.findall(".//replicaInformation")
                if node.findtext("swath") == "IW2"]
    if replica.findtext("chirpSource") != "Nominal" or replica.findtext("pgSource") != "Extracted":
        raise ValueError("Unexpected IW2 replica provenance")
    return dict(grd=grd, orbit=precise, carrier=float(grd.findtext(".//radarFrequency")),
                suppression=float(ins.findtext(".//deltaTSuppr")), bias=float(timing.findtext("swstBias")),
                replica=float(replica.findtext("timeDelay")), lineage=lineage,
                receipts=[manifest_receipt, annotation_receipt, ins_receipt, orbit_receipt])


def as_receipt_window(source, historical):
    root = source.BASE + f"burst_{historical.GROUP}/"
    description, array_receipt = source.read(root + "echo/zarr.json", 4_096)
    array = json.loads(description)
    if array["shape"] != [1548, 24076] or array["data_type"] != "complex64":
        raise ValueError("Different stored public measurement")
    h, w = array["chunk_grid"]["configuration"]["chunk_shape"]
    header_bytes, header_receipt = source.read(root + "zarr.json?swansea_prefix=3328", 3_328, prefix=3_328)
    first = source.packets(header_bytes, 1)[0]
    if (first["swath_number"], first["range_decimation"], first["samples_per_line"]) != (11, 11, 24_076):
        raise ValueError("Measured source is not the declared IW2 packet")
    with ThreadPoolExecutor(max_workers=3) as pool:
        astro = pool.submit(historical.burst_catalogue, source)
        history = pool.submit(historical.indexed_headers, source, root, first)
        with patch.object(historical, "COLUMNS", COLUMNS):
            iq, echoes = historical.read_echo(source, root, h, w)
        focused, catalogue = astro.result()
        clocks, interval = history.result()
    clock = first["coarse_time"] - source.GPS_AT_EPOCH + first["fine_time"]
    mismatch = (clock - source.sec(focused["time_start"])) * 1e3
    if abs(mismatch) > 2:
        raise ValueError("Measured header and focused burst clock diverged")
    prior = json.loads((HERE.parent / "swansea_static_vessel_native" / "receipt.json").read_bytes())
    matching = [item for item in echoes if item["url"].endswith("/8/11")]
    if len(matching) != 1 or matching[0]["sha256"] != prior["native_echo_chunks"][0]["sha256"]:
        raise ValueError("Common waveform chunk does not reproduce the prior result")
    selected_burst = {key: focused[key] for key in (
        "id", "title", "time_start", "time_end", "orbit_calculated_spatial_domains", "polygons"
    )}
    if not all(catalogue["points_inside_vv_catalogue_polygon"]):
        raise ValueError("Selected public focused footprint no longer covers both historical points")
    catalogue_sha = sha256(json.dumps(selected_burst, sort_keys=True).encode("utf8")).hexdigest()
    return dict(iq=iq, header=first, times=clocks, first_column=COLUMNS[0] * w, echoes=echoes,
                selected_burst_sha256=catalogue_sha,
                receipts=[array_receipt, header_receipt, catalogue["receipt"], interval],
                burst_clock_offset_ms=mismatch, echo_columns=COLUMNS)


def geoid_heights(geoid, positions, output):
    if sha256(geoid).hexdigest() != GRID_SHA:
        raise ValueError("Published source grid differs from the previously validated version")
    with TemporaryDirectory(prefix="swansea_egm96_", dir=output) as tmp:
        path = Path(tmp).resolve() / "egm96.tif"
        path.write_bytes(geoid)
        transformer = Transformer.from_pipeline(f"+proj=vgridshift +grids={path.as_posix()} +multiplier=1")
        _, _, height = transformer.transform(*positions.T, np.zeros(len(positions)), errcheck=True)
        del transformer
    return height


def positions(geo, calibrated, wave, positions, heights, fs, width):
    h = wave["header"]
    origin = geo.C / 2 * (h["rank"] * h["pri"] + h["swst"] + calibrated["suppression"]
                          - calibrated["replica"] - calibrated["bias"])
    tx = wave["times"] - h["rank"] * h["pri"]
    centered = tx - np.mean(tx)
    prf = 1 / h["pri"]
    dr = geo.C / (2 * fs)
    x = (np.arange(48, 97), -np.arange(48, 97))
    guard = np.concatenate(x)
    variants = {}
    for name, z in (("ellipsoid_zero", 0.0), ("geoid", heights), ("opposite", -heights)):
        distance, angles = geo.two_way(calibrated["orbit"], geo.xyz(*positions.T, height=z), tx)
        hz = (-2 * calibrated["carrier"] / geo.C) * (distance @ centered) / (centered @ centered)
        local_col = (np.mean(distance, axis=1) - origin) / dr - wave["first_column"]
        col = np.rint(local_col).astype(int)
        row = np.rint((hz / prf + 0.5) * len(tx)).astype(int) % len(tx)
        full_ranges = (distance - origin) / dr - wave["first_column"]
        if (np.min(full_ranges) < 1 + 50 / dr + max(guard)
                or np.max(full_ranges) >= width - 1 - 50 / dr - max(guard)):
            raise ValueError("Proposed berth and background controls lack measured calibrated support")
        variants[name] = (local_col, col, row, hz, angles, guard)
    return origin, variants


def peaks(power, geometry):
    result = {}
    for name, (continuous, cols, rows, unaliased_hz, angles, guard) in geometry.items():
        berth_results = []
        for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
            center = power[row, col]
            background = np.median(power[row, col + guard])
            side = power[(row + np.array([-8, 8])) % power.shape[0], col]
            if min(center, background, *side) <= 0:
                raise ValueError("Unavailable power ratio in a fixed measured cell")
            berth_results.append(dict(
                contrast_db=float(10 * np.log10(center / background)),
                contrast_to_minus_plus_8_bins_db=(10 * np.log10(center / side)).tolist(),
                predicted_angle_deg=float(np.mean(angles[index])),
            ))
        separation = dict(range_samples=float(abs(continuous[1] - continuous[0])),
                          doppler_hz=float(abs(unaliased_hz[1] - unaliased_hz[0])),
                          integer_range_samples=int(abs(cols[1] - cols[0])),
                          integer_periodic_doppler_bins=int(min((rows[1] - rows[0]) % len(power),
                                                               (rows[0] - rows[1]) % len(power))))
        result[name] = dict(archival_berth_readouts=berth_results, point_separation=separation,
                            fixed_centers_and_all_controls_inside_measured_range=True)
    return result


def run(output):
    geo = load("celtic_iw1_base", "celtic_82c1_georeferenced_rd", "measure.py")
    prior = load("swansea_prior", "swansea_static_vessel_native", "verify_berths.py")
    source = geo.sources
    with ThreadPoolExecutor(max_workers=3) as executor:
        auxiliary = executor.submit(production, source)
        waveforms = executor.submit(as_receipt_window, source, prior)
        grid = executor.submit(source.read, GRID_URL, 4_000_000)
        calibrated = auxiliary.result()
        wave = waveforms.result()
        body, grid_receipt = grid.result()
    undulation = geoid_heights(body, prior.POINTS, output)
    h = wave["header"]
    fs = prior.FS
    n = round(fs * h["tx_pulse_length"])
    t = np.arange(n) / fs
    template = np.exp(2j * np.pi * (h["tx_pulse_start_freq"] * t + .5 * h["tx_ramp_rate"] * t * t)) / np.sqrt(n)
    width = wave["iq"].shape[1] - len(template) + 1
    r0, geometry = positions(geo, calibrated, wave, prior.POINTS, undulation, fs, width)
    _, rd, checks = compress(wave["iq"], template)
    band = len(template) * abs(h["tx_ramp_rate"]) / fs
    record = dict(protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                  verified_prior_echo_chunk=True, burst_clock_offset_ms=wave["burst_clock_offset_ms"],
                  echo_columns=wave["echo_columns"], selected_burst_sha256=wave["selected_burst_sha256"],
                  geo_validation=geo.validate_geometry(calibrated),
                  iw2_delay_components_us={key: calibrated[key] * 1e6 for key in ("suppression", "replica", "bias")},
                  calibrated_range_origin_m=r0, chirp_samples=n, iq_shape=list(wave["iq"].shape),
                  native_rd_shape=list(rd.shape), native_rd_finite_nonzero_cells=int(np.count_nonzero(rd)),
                  range_sample_spacing_m=geo.C / (2 * fs), nominal_range_resolution_m=geo.C / (2 * band),
                  grid_height_m=undulation.tolist(), doppler_spacing_hz=1 / (h["pri"] * len(rd)),
                  passive_center_checks=peaks(abs(rd) ** 2, geometry), numerical_checks=checks,
                  receipts=wave["receipts"] + wave["echoes"] + calibrated["receipts"] + [grid_receipt],
                  simultaneous_external_vessel_labels=0, formal_engineering_scored=False)
    record["support_amendment_sha256"] = sha256((HERE / "SUPPORT_AMENDMENT_ZH.md").read_bytes()).hexdigest()
    (output / "results.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(f"Measured native RD {rd.shape}; fixed positive and negative controls recorded.")


def public_replay(output):
    original = json.loads((output / "results.json").read_bytes())
    with TemporaryDirectory(prefix="swansea_rd_replay_", dir=output) as tmp:
        run(Path(tmp))
        repeated = json.loads((Path(tmp) / "results.json").read_bytes())

    # The CMR feed envelope is served independently of its selected burst fields.
    catalogue_digests = []
    for entry in (original, repeated):
        receipt, = [item for item in entry["receipts"] if item["url"] ==
                    "https://cmr.earthdata.nasa.gov/search/granules.json"]
        catalogue_digests.append(receipt.pop("sha256"))
    if original != repeated:
        raise ValueError("The selected burst, waveform receipts or stable result changed")
    record = dict(stable_replay_equal=True, distinct_cmr_response_sha256=catalogue_digests,
                  selected_burst_sha256=original["selected_burst_sha256"],
                  results_sha256=sha256((output / "results.json").read_bytes()).hexdigest(),
                  formal_engineering_scored=False)
    (output / "verification.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--verify", action="store_true", help="Repeat against an existing result")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.verify:
        public_replay(args.output)
    else:
        run(args.output)

"""Select and verify one geometry-predeclared 32-pulse Valencia group-8 VH window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep

import numpy as np
from scipy.signal import fftconvolve
from shapely import box
from urllib3.exceptions import HTTPError
import zstandard

HERE = Path(__file__).resolve().parent
GEO = HERE.parent / "valencia_rd_footprint"
sys.path.insert(0, str(GEO))

import footprint as model
from coverage import BUCKET, CLOSE, EXPECTED, LISTING, Reader, packet_json
import check_baltic_echo as source

GROUP = 8
COLUMNS = (3, 4, 5)
PULSES = 32
CAP = 2 * 1024**2
PORT_STEP = .001
BEAM_HALF_DEG = .115
BIASES = (-.05, 0., .05)
RANGE_HALO_M = 800.
METADATA_PREFIX = 2_850_000


def get_pulses(reader, group):
    base = f"{BUCKET}{model.PRODUCT}/burst_{GROUP}/"
    zarr = reader.json(base + "echo/zarr.json", 4096)
    block, size = reader.read(base + "zarr.json", METADATA_PREFIX, span=(0, METADATA_PREFIX))
    text = block.decode("ascii")
    close = CLOSE.search(text)
    if close is None:
        raise ValueError("Packet list did not fit the predeclared exact prefix")
    records = [q for _, _, q in packet_json(text[:close.start()])]
    nr, nc = zarr["shape"]
    if len(records) != nr or nc != group["raw_samples_per_pulse"] or zarr["data_type"] != "complex64":
        raise ValueError("Group metadata or count differs from the prior exact read")
    first = records[0]
    keys = EXPECTED + ("tx_pulse_start_freq", "tx_ramp_rate", "instrument_configuration_id", "elevation_beam_address")
    valid = np.array([p["pri_count"] == first["pri_count"] + i and p["sync_marker_valid"] and not p["error_flag"]
                      and p["signal_type_name"] == "echo" and not p["ssb_flag"] and all(p[k] == first[k] for k in keys)
                      for i, p in enumerate(records)])
    if not valid.all() or first["instrument_configuration_id"] != 5 or model.time_utc(first).isoformat() != group["actual_pulses_utc"][0]:
        raise ValueError("Group-8 packet validity and time could not be fully established")
    addresses = np.array([x["azimuth_beam_address"] for x in records])
    segments = np.split(np.arange(nr), np.flatnonzero((np.diff(addresses) < 0) | (np.diff(addresses) > 1)) + 1)
    run = max(segments, key=len)
    if len(run) < 1000 or addresses[run[-1]] <= addresses[run[0]]:
        raise ValueError("Stable monotonically ordered acquisition commands could not be established")
    time = np.array([(model.time_utc(x) - model.TARGET).total_seconds() for x in records])
    return records, zarr["chunk_grid"]["configuration"]["chunk_shape"], addresses, run, time, size


def choose(orbit, grid, meta, package, pulse_data):
    _, (rows, cols), address, contiguous, time, _ = pulse_data
    earth, area, whole, cell = model.cells(grid, PORT_STEP)
    earth, area = earth[whole], area[whole]
    x = orbit(time)
    v = orbit(time, 1)
    unit = v / np.linalg.norm(v, axis=1)[:, None]
    duration = time[contiguous[-1]] - time[contiguous[0]]
    rate = package["azimuth_steering_rate_degrees_per_second"]
    angle = (address - (address[contiguous[-1]] + address[contiguous[0]]) / 2) * rate * duration / (
        address[contiguous[-1]] - address[contiguous[0]])
    first = max(contiguous[0], meta["rank"])
    last = contiguous[-1]
    starts = np.arange(first, last - PULSES + 2)
    # A predeclared block layout keeps the anonymous request to exactly three objects.
    starts = starts[starts // rows == (starts + PULSES - 1) // rows]
    stops = starts + PULSES
    counts = np.zeros((len(BIASES), len(starts)), dtype=int)
    km2 = np.zeros_like(counts, dtype=float)
    expected_lags = [min(COLUMNS) * cols, (max(COLUMNS) + 1) * cols - meta["range_chirp_samples"]]
    origin, spacing = meta["slant_origin_before_instrument_adjustments_m"], meta["sample_spacing_m"]
    slant_guard = cell + RANGE_HALO_M + model.TIMING_GUARD
    for first_cell in range(0, len(earth), 96):
        xyz = earth[first_cell:first_cell + 96]
        disp = xyz[:, None, :] - x[None, :, :]
        slant = np.linalg.norm(disp, axis=2)
        look = np.rad2deg(np.arcsin(np.einsum("ijk,jk->ij", disp, unit) / slant))
        range_good = (slant - slant_guard >= origin + expected_lags[0] * spacing) & (
            slant + slant_guard <= origin + expected_lags[1] * spacing)
        angular = np.rad2deg(np.arcsin(cell / (slant - cell))) + .0001
        for index, bias in enumerate(BIASES):
            matches = range_good & (abs(look - angle - bias) + angular <= BEAM_HALF_DEG)
            history = np.pad(np.cumsum(matches, axis=1, dtype=np.int16), ((0, 0), (1, 0)))
            full = history[:, stops] - history[:, starts] == PULSES
            counts[index] += full.sum(axis=0)
            km2[index] += (full * area[first_cell:first_cell + 96, None]).sum(axis=0)
    i = min(range(len(starts)), key=lambda k: (-min(counts[:, k]), -counts[1, k], starts[k]))
    if counts[1, i] == 0:
        return None
    j = int(starts[i])
    return j, {"storage_slow_time_chunk": j // rows, "selected_actual_pulse_indices": [j, j + PULSES - 1],
               "selected_actual_beam_code_start_end": [int(address[j]), int(address[j + PULSES - 1])],
               "longest_increasing_command_interval": [int(contiguous[0]), int(contiguous[-1])],
               "longest_interval_beam_codes": [int(address[contiguous[0]]), int(address[contiguous[-1]])],
               "nominal_ground_cells_by_pointing_offset_deg": {format(a, "+.2f"): int(n) for a, n in zip(BIASES, counts[:, i], strict=True)},
               "nominal_ground_area_km2_by_pointing_offset_deg": {format(a, "+.2f"): float(n) for a, n in zip(BIASES, km2[:, i], strict=True)},
               "lag_bounds_predeclared": expected_lags, "candidate_windows_checked": len(starts)}


def decode(reader, stock, row, chunk, chosen, config, records):
    whole = []
    a, b = chunk
    for col in COLUMNS:
        blob, status = reader.read(f"{source.PUBLIC}{model.PRODUCT}/burst_{GROUP}/echo/c/{row}/{col}", max_bytes=stock[col])
        if status != 200 or len(blob) != stock[col]:
            raise ValueError("Targeted echo object differs from bound inventory")
        pieces = zstandard.ZstdDecompressor().decompress(blob, max_output_size=8 * a * b)
        whole.append(np.frombuffer(pieces, dtype="<c8").reshape(a, b))
    offset = chosen - row * a
    slabs = np.concatenate(whole, axis=1)[offset:offset + PULSES].astype(np.complex128)
    if slabs.shape != (PULSES, len(COLUMNS) * b) or not np.isfinite(slabs).all() or not slabs.real.any() or not slabs.imag.any():
        raise ValueError("Targeted echo window is incomplete")
    packet = records[chosen]
    m = config["range_chirp_samples"]
    t = np.arange(m) * 2 * config["sample_spacing_m"] / model.C
    x = np.exp(2j * np.pi * (packet["tx_pulse_start_freq"] * t + .5 * packet["tx_ramp_rate"] * t**2)) / np.sqrt(m)
    rc = fftconvolve(slabs, x[::-1].conj()[None, :], mode="valid", axes=1)
    apodized = rc * np.hanning(PULSES)[:, None]
    rd = np.fft.fftshift(np.fft.fft(apodized, axis=0, norm="ortho"), axes=0)
    sites = [(0, 0), (PULSES // 2, rc.shape[1] // 2), (PULSES - 1, rc.shape[1] - 1)]
    er = float(max(abs(rc[i,j] - np.vdot(x, slabs[i,j:j+m])) for i,j in sites) / np.max(abs(rc)))
    ed = float(max(abs(rd[i,j] - np.dot(np.exp(-2j * np.pi * (i-PULSES//2) * np.arange(PULSES) / PULSES), apodized[:,j]) /
                       np.sqrt(PULSES)) for i,j in sites) / np.max(abs(rd)))
    if not np.isfinite(rd).all() or max(er, ed) >= 2e-12:
        raise ValueError("Exact sample preparation did not reproduce direct transforms")
    return {"native_rd_shape": list(rd.shape), "direct_correlation_relative_error": er, "direct_dft_relative_error": ed,
            "selected_source_utc": [model.time_utc(records[k]).isoformat() for k in (chosen, chosen + PULSES - 1)]}


def save(receipt):
    (HERE / "target_window.json").write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8")


def orbit_with_body_retry():
    for i in range(3):
        try:
            return model.precise_states()
        except HTTPError:
            if i == 2:
                raise
            sleep(.25 * (i + 1))


def run(ocean):
    baseline = (GEO / "footprint.json").read_bytes()
    instrument = json.loads((GEO / "ancillary.json").read_bytes())
    cfg = json.loads(baseline)["groups"]["8"]
    validated = json.loads((model.VALENCIA / "valencia_reference.json").read_bytes())["catalog"]
    entry, = [x for x in validated["bursts"] if x["concept_id"] == cfg["previous_asf_id"]]
    if not np.isclose(entry["diagnostic_rect_intersection_fraction"], 1., atol=1e-12, rtol=0):
        raise ValueError("Prior verified catalog coverage does not support the full proposed port rectangle")
    reader = Reader()
    with ThreadPoolExecutor(2) as pool:
        orb = pool.submit(orbit_with_body_retry)
        pulse_data = get_pulses(reader, cfg)
        orbit, states = orb.result()
    coast = model.marine_polygon(json.loads(ocean.read_bytes()), box(-1., 38., .5, 40.))
    area = box(*model.PORT_DIAGNOSTIC_RECTANGLE).intersection(coast)
    pick = choose(orbit, area, cfg, instrument, pulse_data)
    out = dict(group=GROUP, source_footprint_sha256=sha256(baseline).hexdigest(),
               public_ancillary_bytes=reader.used + states["bytes"],
               actual_waveform_bytes=0, actual_calibrated_search_area_km2=None,
               actual_scoring_area_km2=None, ais_read=False, instrument_absolute_boresight_calibrated=False)
    if pick is None:
        out["state"] = "no_window_admitted_by_nominal_model"
        save(out)
        return
    j, selection = pick
    out.update(selection, state="geometry_preselected_no_waveform_read")
    row = selection["storage_slow_time_chunk"]
    listing = reader.json(f"{LISTING}{model.PRODUCT}/burst_{GROUP}/echo/c?recursive=true&limit=200", 128000)
    stock = {int(q["path"].rsplit("/", 1)[-1]): int(q["size"]) for q in listing if q["type"] == "file"
             and int(q["path"].split("/")[-2]) == row
             and int(q["path"].rsplit("/", 1)[-1]) in COLUMNS}
    if set(stock) != set(COLUMNS) or sum(stock.values()) > CAP:
        raise ValueError("Exact official range-object list exceeds the 2 MiB science cap")
    out.update(public_ancillary_bytes=reader.used + states["bytes"], source_object_bytes=stock,
               waveform_request_budget_bytes=CAP)
    save(out)
    print("geometric selection", selection, "exact waveform bytes", sum(stock.values()), flush=True)
    source.LIMIT = CAP
    wave = source.BoundedReader()
    try:
        diagnostics = decode(wave, stock, row, pulse_data[1], j, cfg, pulse_data[0])
        out.update(diagnostics, actual_waveform_bytes=wave.total, state="actual_targeted_native_rd_verified")
    except (ValueError, OSError, zstandard.ZstdError) as error:
        out.update(actual_waveform_bytes=wave.total, state="bounded_read_incomplete", error_type=type(error).__name__)
    save(out)
    print(out["state"], out["actual_waveform_bytes"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ocean", type=Path)
    run(cli.parse_args().ocean)

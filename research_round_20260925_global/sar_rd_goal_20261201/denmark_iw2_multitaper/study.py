"""Compare fixed Hann and DPSS spectra on two measured Danish IW2 apertures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
from scipy.signal.windows import dpss
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "denmark_nms_centroid_ablation"))
from study import GPS, EQUAL_AREA, FOCUSED, GROUND, METRIC, RADII, group30, plain
from blind_support_search import grids, rd_peak_scores, save, suppress
from measure_iw2 import geo, group, production, src
from official_reference import T, read_tracks


def power_spectrum(rc, taper):
    weighted = rc * taper[:, None]
    spectrum = np.fft.fftshift(np.fft.fft(weighted, axis=0, norm="ortho"), axes=0)
    return np.abs(spectrum) ** 2


def aperture(number, native, source):
    if number == 30:
        times = tuple(src.iso(v) for v in native["time"][[0, -1]])
        if times != group30.LAST_FIRST or native["row_range"] != (695, 759):
            raise ValueError("Changed group 30 measuring interval")
    header = native["header"]
    if header["rank"] != source["rank"] or abs(header["pri"] - source["pri"]) > 1e-12:
        raise ValueError("Pulse and reference replica timing diverged")
    window = geo.prepare(native, source)
    n = window["processing"]["reference_chirp_samples"]
    t = np.arange(n) / geo.FS
    chirp = np.exp(2j * np.pi * (header["tx_pulse_start_freq"] * t + .5 * header["tx_ramp_rate"] * t ** 2))
    rc = fftconvolve(native["iq"].astype(np.complex128), chirp[None, ::-1].conj() / np.sqrt(n), axes=1, mode="valid")
    if list(rc.shape) != window["processing"]["rd_shape"] or len(rc) != 64:
        raise ValueError("Changed range/Doppler support")
    return window, rc


def positions(number, source, native, receipts, tapers, bandwidth_control=None, additional_spectra=None):
    if number == 30:
        grid = group30.GRID
        old = plain(ROOT / "denmark_iw2_group30_blind" / "results_lock.json")
        epoch = src.EPOCH.timestamp() + float(np.mean(native["time"][[0, -1]]))
    else:
        grid = FOCUSED / "grid500_common_minus6.json"
        old = plain(FOCUSED / "blind_support_result_lock.json")
        epoch = T
    echo = [i for i in receipts if i["data_class"] == "echo"]
    assert len(echo) == 16 and sum(i["bytes"] for i in echo) == old["waveform_bytes"]
    if number == 30:
        assert [i["sha256"] for i in echo] == old["echo_object_sha256"]
    points, grid_hash = grids(grid, parent_count=24 if number == 30 else 18)
    assert grid_hash == old.get("grid_sha256", old.get("qualification_sha256"))
    ground = np.stack(GROUND.transform(*points.T), axis=-1)
    target = geo.xyz(*GPS.transform(*points.T))
    window, rc = aperture(number, native, source)
    tx = window["tx_time"]
    centered = tx - np.mean(tx)
    path, _ = geo.two_way(source["orbit"], target, tx)
    hz = (-2 * source["carrier"] / geo.C) * ((path @ centered) / np.dot(centered, centered))
    distance = np.mean(path, axis=1)
    single = power_spectrum(rc, tapers[0])
    spectra = {"hann": power_spectrum(rc, np.hanning(len(rc))), "dpss_single": single,
               "dpss_two": (single + power_spectrum(rc, tapers[1])) / 2}
    if bandwidth_control is not None:
        shift = bandwidth_control["symmetric_shift_bins"]
        shifted = np.hanning(len(rc)) * np.exp(2j * np.pi * shift * np.arange(len(rc)) / len(rc))
        spectra["matched_hann"] = (power_spectrum(rc, shifted) + power_spectrum(rc, shifted.conj())) / 2
    if additional_spectra is not None:
        spectra.update(additional_spectra(rc))
    protocol = {}
    candidates = {}
    cap = old["distinct_alarms_240m"]
    for name, power in spectra.items():
        ids, scores, supported = rd_peak_scores(power, hz, distance, 1 / window["prf"],
                                               window["nominal_r0"], geo.C / (2 * geo.FS))
        assert supported == old["range_supported_cells"]
        selected = suppress(points, ground, ids, scores)
        digest = sha256(np.asarray(selected, dtype="<i4").tobytes()
                        + ids.astype("<i4").tobytes() + scores.astype("<f8").tobytes()).hexdigest()
        if name == "hann" and (digest != old["score_commitment_sha256"]
                               or len(selected) != cap or len(ids) != old["above_fixed_rule"]):
            raise ValueError("The historical Hann score did not reproduce")
        protocol[name] = dict(passing_cells=len(ids), retained_reports=len(selected),
                              capped_reports=min(cap, len(selected)), score_sha256=digest)
        candidates[name] = ground[selected]
    parents = plain(grid)["centers_6933"]
    region = unary_union([box(x - 250, y - 250, x + 250, y + 250) for x, y in parents])
    summary = dict(grid_sha256=grid_hash, support_cells=len(points), waveform_bytes=old["waveform_bytes"],
                   waveform_sha256=[i["sha256"] for i in echo], shared_original_cap=cap, arms=protocol)
    return summary, candidates, region, epoch


def reference(number, archive, region, epoch):
    tracks, receipt, position_at = read_tracks(ROOT, transform(GPS.transform, region), None, archive,
                                               burst=number, center=epoch)
    eligible = []
    for track in tracks.values():
        position, _ = position_at(track, epoch, 30)
        if position and region.covers(Point(EQUAL_AREA.transform(*position))):
            eligible.append(position)
    if len(eligible) != 1:
        raise ValueError("Changed original one-reference cohort")
    return np.asarray(METRIC.transform(*eligible[0])), receipt["crc32_of_public_csv"]


def match(reports, xy):
    nearest = float(np.linalg.norm(reports - xy, axis=1).min()) if len(reports) else None
    hits = {r: int(nearest is not None and nearest <= r) for r in RADII}
    return dict(reports=len(reports), nearest_m=nearest, matches=hits,
                unassociated_identity_unknown={r: len(reports)-hits[r] for r in RADII})


def run(archive, output, *, bandwidth_control=None, additional_spectra=None, protocol=HERE / "PROTOCOL_ZH.md"):
    tapers, ratios = dpss(64, 1.5, Kmax=2, return_ratios=True)
    np.testing.assert_allclose(tapers @ tapers.T, np.eye(2), rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(ratios) < 0) and np.all(ratios > .9)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calibration_job = pool.submit(production)
        first = pool.submit(group, 30, group30.META)
        native30, _, echo30 = first.result()
        source = calibration_job.result()
    native33, _, echo33 = group()
    registered = plain(group30.REGISTERED)["receipts"]
    verified = {(i["url"], i["bytes"]): i["sha256"] for i in registered}
    for item in source["receipts"] + echo33:
        if verified.get((item["url"], item["bytes"])) != item["sha256"]:
            raise ValueError("Changed qualified group 33 waveform or common calibration")
    staged = {30: positions(30, source, native30, echo30, tapers, bandwidth_control, additional_spectra),
              33: positions(33, source, native33, echo33, tapers, bandwidth_control, additional_spectra)}
    lock_path = output / "lock.json"
    record = dict(groups={k: g[0] for k, g in staged.items()}, dpss_time_half_bandwidth=1.5,
                  dpss_concentration_eigenvalues=ratios.tolist(), association_radii_m=RADII,
                  complete_ship_truth=False, ais_unread_at_lock=True,
                  protocol_sha256=sha256(protocol.read_bytes()).hexdigest())
    if bandwidth_control is not None:
        record["bandwidth_control"] = bandwidth_control
    save(lock_path, record)
    print("Hann commitments reproduced. Spectral arms frozen before AIS.", flush=True)
    groups = {}
    for number, (fields, candidates, region, epoch) in staged.items():
        xy, crc = reference(number, archive, region, epoch)
        cap = fields["shared_original_cap"]
        groups[number] = dict(official_ais_crc32=crc, references=1,
                              arms={name: dict(fixed_8db=match(alarms, xy), up_to_original_cap=match(alarms[:cap], xy))
                                    for name, alarms in candidates.items()})
    save(output / "results.json", dict(groups=groups, independent_acquisitions=1, formal_engineering_scored=False,
                                        lock_sha256=sha256(lock_path.read_bytes()).hexdigest()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.official_archive, args.output)

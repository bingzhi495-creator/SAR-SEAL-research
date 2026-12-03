"""Replay two already defined Valencia fixed-anchor windows with exact orbit clocks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import requests

C = 299792458.
RANGE_NULL_M = (-500., -250., 250., 500.)
TIME_NULL_S = (-.03, .03)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUTS = ("lock.json", "results.json")
FOOTPRINT_IDS = ("G3522241517-ASF", "G3522283156-ASF")
sys.path.insert(0, str(ROOT / "valencia_grd_second_locality"))
import probe as other
import align_static as base
from bounded_cog import BoundedCog
import target_window as target


def two_leg_path(orbit, points, transmit):
    """Return ECEF two-leg length and solve the receive clock for fixed points."""
    from_source = np.linalg.norm(orbit(transmit)[None, :, :] - points[:, None, :], axis=-1)
    receive = transmit[None, :] + 2. * from_source / C
    for _ in range(4):
        to_receiver = np.linalg.norm(orbit(receive) - points[:, None, :], axis=-1)
        length = from_source + to_receiver
        update = transmit[None, :] + length / C
        residual = np.max(np.abs(update - receive))
        receive = update
    if not np.isfinite(length).all() or residual >= 1.e-12:
        raise ValueError("Receive light-time equation did not close")
    return length, receive


def official_replica(registered):
    n = registered["exact_annotation_bytes"]
    expected = registered["annotation_sha256"]
    source = registered["geolocation_annotation_url"]
    headers = {"Range": f"bytes=0-{n-1}", "Accept-Encoding": "identity"}
    for do_proxy in (False, True):
        try:
            with requests.Session() as client:
                client.trust_env = do_proxy
                client.auth = lambda req: req
                with client.get(source, headers=headers, stream=True, allow_redirects=False, timeout=(5, 15)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes 0-{n-1}/{n}":
                        raise ValueError("Expected bounded same-take annotation transport")
                    data = response.raw.read(n)
            break
        except (requests.ConnectionError, requests.Timeout, TimeoutError):
            continue
    else:
        raise OSError("No exact official GRD annotation transport")
    if len(data) != n or sha256(data).hexdigest() != expected:
        raise ValueError("Official annotation changed since the same-take read")
    root = ET.fromstring(data)
    for elem in root.iter():
        elem.tag = elem.tag.rsplit("}", 1)[-1]
    header = root.find("adsHeader")
    keys = ("missionId", "missionDataTakeId", "absoluteOrbitNumber", "polarisation")
    if tuple(header.findtext(k) for k in keys) != ("S1C", "19124", "2199", "VH"):
        raise ValueError("Reference replica does not match study take")
    replica, = [r.find("referenceReplica") for r in root.findall(".//replicaInformation")
                if r.findtext("swath") == "IW3"]
    chirp = replica.findtext("chirpSource")
    if chirp != "Nominal":
        raise ValueError("Previous nominal pulse correlation is inconsistent with reference source")
    return dict(url=source, actual_bytes=n, sha256=expected, chirp_source=chirp,
                pg_source=replica.findtext("pgSource"), replica_time_s=float(replica.findtext("timeDelay")))


def read(section, name):
    return other.source_file(section, name)


def exact_footprint(concept):
    for proxy in (False, True):
        try:
            with requests.Session() as client:
                client.trust_env = proxy
                client.auth = lambda req: req
                with client.get(base.geo.CMR, params={"concept_id": concept, "page_size": 1},
                                stream=True, allow_redirects=False, timeout=(5, 8)) as response:
                    response.raise_for_status()
                    payload = response.raw.read(15001, decode_content=True)
            if len(payload) > 15000:
                raise ValueError("Exact public footprint exceeds its metadata cap")
            row, = json.loads(payload)["feed"]["entry"]
            if row["id"] != concept:
                raise ValueError("Unexpected CMR concept identifier")
            return base.geo.geometry(row), dict(id=concept, bytes=len(payload), sha256=sha256(payload).hexdigest())
        except (requests.RequestException, TimeoutError):
            continue
    raise OSError(f"No bounded public CMR footprint for {concept}")


def save(path, receipt):
    with path.open("x", encoding="utf8", newline="\n") as output:
        json.dump(receipt, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


def stationarity(orbit, points, time):
    return np.linalg.norm(orbit(time) - points[:, None, :], axis=-1)


def contrast(a, b):
    epsilon = 1.e-20
    return 10 * np.log10((a + epsilon) / (b + epsilon))


def quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist()


def replay(orbit, coords, samples, time, cfg, aux, ref, receiver_latch, adjustment, carrier, groups):
    points = base.geo.ground_xyz(coords)
    clock0 = cfg["rank"] * cfg["pri_s"] + cfg["swst_s"]
    latch_transmit = time + receiver_latch - cfg["rank"] * cfg["pri_s"]
    receive_transmit = time - clock0
    center = stationarity(orbit, points, time)
    half_path, receive = two_leg_path(orbit, points, latch_transmit)
    half_path *= .5
    alt_path = .5 * two_leg_path(orbit, points, receive_transmit)[0]
    mid = stationarity(orbit, points, .5 * (latch_transmit[None, :] + receive))
    previous = stationarity(orbit, points, time + .5 * cfg["rank"] * cfg["pri_s"])
    delay_m = .5 * C * adjustment
    paths = {
        "zero_previous": (center, 0.),
        "old_empirical": (previous, -80.),
        "production_range_only": (center, -delay_m),
        "two_leg_latch_only": (half_path, 0.),
        "two_leg_latch_production": (half_path, -delay_m),
        "two_leg_receive_tag_production": (alt_path, -delay_m),
        "mid_time_latch_production": (mid, -delay_m),
        "reversed_production_range_sign": (half_path, delay_m),
    }
    wave = 4 * np.pi * carrier / C

    def score(distance, shift, wrong_phase=False):
        start, stop = ref["lag_bounds_predeclared"]
        lag = (distance + shift - cfg["slant_origin_before_instrument_adjustments_m"]) / cfg["sample_spacing_m"]
        if lag.min() < start or lag.max() >= stop:
            raise ValueError("A preregistered read exceeds observed interpolation support")
        saw = np.exp(1j * wave * (distance - distance[:, :1]))
        return base.scores(distance, samples, cfg, aux, ref, shift, saw, conj=wrong_phase)

    results = {}
    series = {}
    for name, (distance, shift) in paths.items():
        observed, averaged = score(distance, shift)
        null, average_null = np.median([score(distance, shift + off) for off in RANGE_NULL_M], axis=0)
        series[name] = observed, contrast(observed, null), contrast(averaged, average_null)

    origin_power, origin_contrast, _ = series["zero_previous"]
    for name, (observed, coherent, incoherent) in series.items():
        results[name] = {}
        for label, mask in groups.items():
            results[name][label] = dict(
                anchors=int(mask.sum()), coherent_contrast_db=quantiles(coherent[mask]),
                positive_coherent_controls=int(np.count_nonzero(coherent[mask] > 0.)),
                incoherent_contrast_db=quantiles(incoherent[mask]),
                paired_coherent_contrast_minus_origin_db=quantiles((coherent-origin_contrast)[mask]),
                coherent_power_vs_origin_power_db=quantiles(contrast(observed, origin_power)[mask]),
            )

    latch_power = series["two_leg_latch_production"][0]
    wrong_phase = score(half_path, -delay_m, True)[0]
    wide_controls = {}
    for offset in TIME_NULL_S:
        wrong_path = .5 * two_leg_path(orbit, points, latch_transmit + offset)[0]
        wide_controls[str(offset)] = score(wrong_path, -delay_m)[0]
    return dict(arms=results,
                primary_sign_and_time_controls={label: dict(
                    correct_vs_conjugate_db=quantiles(contrast(latch_power, wrong_phase)[mask]),
                    correct_vs_time_controls_db={off: quantiles(contrast(latch_power, null)[mask])
                                                 for off, null in wide_controls.items()})
                    for label, mask in groups.items()},
                relative_clock_of_scattering_midpoint_minus_packet_s=quantiles(
                    (.5 * (latch_transmit[None, :] + receive) - time[None, :]).ravel()),
                physical_half_path_minus_nominal_m=quantiles((half_path - center).ravel()),
                max_abs_half_path_minus_midpoint_m=float(np.max(np.abs(half_path - mid))),
                max_abs_relative_phase_change_vs_origin_rad=float(np.max(np.abs(
                    wave * ((half_path-half_path[:, :1]) - (center-center[:, :1]))))),
                max_abs_path_diff_latch_vs_receive_tag_m=float(np.max(np.abs(half_path - alt_path))))


def load_inputs():
    cfg = read("valencia_rd_footprint", "footprint.json")[0]["groups"]["8"]
    aux = read("valencia_rd_footprint", "ancillary.json")[0]
    prod = read("valencia_electronic_beam", "beams.json")[0]["official_IW3_VH_timing"]
    grd = read("valencia_port_ground_readout", "grd_annotation.json")[0]
    old_y4, y4_digest = read("valencia_grd_static_alignment", "alignment.json")
    old_y3, y3_digest = read("valencia_grd_second_locality", "validation.json")
    ref_y4, y4_ref_digest = read("valencia_port_target_window", "target_window.json")
    reader = base.Reader()
    cog = BoundedCog(grd["same_take_vh_cog_url"])
    with ThreadPoolExecutor(6) as jobs:
        orbit_job = jobs.submit(base.orbit_with_body_retry)
        chart_job = jobs.submit(base.fixed_buildings)
        pulse_job = jobs.submit(target.get_pulses, reader, cfg)
        parent_job, burst_job = (jobs.submit(exact_footprint, concept) for concept in FOOTPRINT_IDS)
        annotation_job = jobs.submit(official_replica, grd)
        cog.header()
        orbit, orbit_meta = orbit_job.result()
        chart, chart_number, chart_bytes, chart_sha = chart_job.result()
        packet_data = pulse_job.result()
        parent, parent_meta = parent_job.result()
        burst, burst_meta = burst_job.result()
        annotation = annotation_job.result()
    polygons = {FOOTPRINT_IDS[1]: parent.intersection(burst)}
    if chart_sha != old_y4["fixed_chart_response_sha256"] or chart_sha != old_y3["fixed_chart_sha256"]:
        raise ValueError("External fixed chart is no longer the previously validated input")
    if cog.prefix_sha256 != old_y3["grd_prefix_sha256"] or cog.prefix_sha256 != old_y4["grd_cog_header_sha256"]:
        raise ValueError("External same-take imagery differs from the prior bounded read")
    if y4_ref_digest != old_y4["source_target_sha256"] or y4_digest != old_y3["predecessor_alignment_sha256"]:
        raise ValueError("Prior records no longer bind the same controls and waveform windows")

    packets, _, _, _, times, _ = packet_data
    first, last = ref_y4["selected_actual_pulse_indices"]
    time_y4 = times[first:last+1]
    pulses_y4 = packets[first:last+1]
    bounds = [base.geo.time_utc(p).isoformat() for p in (pulses_y4[0], pulses_y4[-1])]
    if bounds != ref_y4["selected_source_utc"]:
        raise ValueError("Could not bind original y4 pulse endpoints")
    to_pixel, to_wgs = base.projection(cog)
    selected_y4, fields = base.candidate_pixels(chart, cog, to_pixel, to_wgs, orbit, time_y4, ref_y4, cfg, aux)
    y4_coords, fit, held = base.split(selected_y4)
    if fields["read_primary_tiles"] != [73] or (fit.sum(), held.sum()) != (11, 8):
        raise ValueError("Could not reproduce original split and tile")
    y4 = dict(ref=ref_y4, packets=pulses_y4, time=time_y4, coords=y4_coords, groups={"fit":fit,"held":held})

    ref_y3, pulses_y3, time_y3, polygon = other.support(orbit, cfg, aux, packet_data, polygons)
    y3_coords, fields = other.chart_controls(chart, cog, orbit, time_y3, ref_y3, cfg, aux, polygon)
    if fields["anchor_set_sha256"] != old_y3["anchor_set_sha256"] or len(y3_coords) != 41:
        raise ValueError("Could not reproduce locked y3 static controls")
    ref_y3["source_object_bytes"] = other.stock_sizes(reader)
    stock = {str(k): v for k, v in ref_y3["source_object_bytes"].items()}
    if stock != old_y3["source_object_bytes"]:
        raise ValueError("Raw object inventory differs from the validated window")
    y3 = dict(ref=ref_y3, packets=pulses_y3, time=time_y3, coords=y3_coords,
              groups={"held":np.ones(len(y3_coords), dtype=bool)})
    delay = prod["deltaTSuppr"] - annotation["replica_time_s"] - prod["swstBias"]
    if not (0. < delay < 2.e-6) or not 5.4e9 < prod["radarFrequency"] < 5.5e9:
        raise ValueError("Observed instrument values are out of expected physical scale")
    lock = dict(protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                proven_metadata=dict(annotation=annotation, orbit=orbit_meta, chart_records=chart_number,
                                     chart_bytes=chart_bytes, chart_sha256=chart_sha,
                                     pulse_and_inventory_bytes=reader.used, grd_cog_bytes=cog.used,
                                     catalog_footprints=[parent_meta, burst_meta],
                                     decoded_tiles=sorted(cog.by_tile)),
                clocks=dict(pri_s=cfg["pri_s"], rank=cfg["rank"], swst_s=cfg["swst_s"],
                            spacing_m=cfg["sample_spacing_m"], production=prod,
                            range_zero_shift_s=delay, range_zero_shift_m=.5*C*delay),
                previous_static_results_sha256={"y4":y4_digest,"y3":y3_digest},
                reference_counts={"y4_fit":int(fit.sum()),"y4_held":int(held.sum()),"y3_held":len(y3_coords)},
                raw_predeclared_windows={
                    name:dict(pulses=item["ref"]["selected_actual_pulse_indices"],
                              lag_bounds=item["ref"]["lag_bounds_predeclared"],
                              anchor_control_records_sha256=sha256(item["coords"].astype("<f8").tobytes()).hexdigest(),
                              source_object_bytes=item["ref"]["source_object_bytes"])
                    for name, item in (("y4",y4),("y3",y3))
                },
                actual_waveform_bytes=0, formal_confirmation_scored=False, evaluated_search_area_km2=None)
    return orbit, cfg, aux, prod, delay, y4, y3, lock


def study(directory):
    orbit, cfg, aux, prod, delay, y4, y3, lock = load_inputs()
    lock_path = directory / "lock.json"
    save(lock_path, lock)
    print("Both GRD locations and all correction arms fixed before raw replay.", flush=True)
    result = {}
    for name, item in (("y4", y4), ("y3", y3)):
        samples, waveform = base.iq_replay(item["ref"], cfg, item["packets"])
        result[name] = replay(orbit, item["coords"], samples, item["time"], cfg, aux, item["ref"],
                              prod["deltaTXLatch"], delay, prod["radarFrequency"], item["groups"])
        result[name]["waveform_bytes"] = waveform
        print(name, "waveform bytes", waveform, flush=True)
    for name in ("y4", "y3"):
        prior, _ = read("valencia_grd_static_alignment" if name=="y4" else "valencia_grd_second_locality",
                        "alignment.json" if name=="y4" else "validation.json")
        origin_reported, old_reported = (
            ("held_zero_range_and_zero_clock_median_coherent_contrast_db", "held_coherent_contrast_db_median")
            if name=="y4" else ("nominal_zero_shift_vs_own_range_null_db_median", "fixed_median_coherent_vs_range_null_db")
        )
        for arm, reported in (("zero_previous",origin_reported), ("old_empirical",old_reported)):
            if not np.isclose(result[name]["arms"][arm]["held"]["coherent_contrast_db"][1], prior[reported],
                              rtol=0., atol=2.e-8):
                raise ValueError(f"Physical replay does not reproduce {name} {arm} baseline")
    gate = {}
    for name, location in result.items():
        primary = location["arms"]["two_leg_latch_production"]["held"]
        gate[name] = primary["coherent_contrast_db"][1] > 0. and primary["paired_coherent_contrast_minus_origin_db"][1] > 0.
    save(directory / "results.json", dict(lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                                         results=result, both_prior_baselines_reproduced=True,
                                         joint_fixed_control_gate=all(gate.values()), gate_by_location=gate,
                                         formal_confirmation_scored=False, evaluated_search_area_km2=None))


def verification(published, replayed):
    locks = []
    results = []
    transports = []
    digests = []
    for directory in (published, replayed):
        raw_lock = (directory / "lock.json").read_bytes()
        raw_result = (directory / "results.json").read_bytes()
        lock, result = json.loads(raw_lock), json.loads(raw_result)
        lock_digest = sha256(raw_lock).hexdigest()
        if result.pop("lock_sha256") != lock_digest:
            raise ValueError("Timing result does not match its own frozen lock")
        catalog = lock["proven_metadata"]["catalog_footprints"]
        if tuple(x["id"] for x in catalog) != FOOTPRINT_IDS or any(not 0 < x["bytes"] <= 15000 for x in catalog):
            raise ValueError("Catalogue transport exceeds the registered scope")
        transports.append(catalog)
        # CMR places generated download links in the body, which can change between
        # requests. Anchor-set digests and the exact CMR concepts remain in the lock.
        lock["proven_metadata"]["catalog_footprints"] = list(FOOTPRINT_IDS)
        locks.append(lock)
        results.append(result)
        digests.append(dict(lock_sha256=lock_digest, results_sha256=sha256(raw_result).hexdigest()))
    if locks[0] != locks[1] or results[0] != results[1]:
        raise ValueError("Independent timing replay did not reproduce the lock and numeric outputs")
    return dict(frozen_lock_values_match_after_catalog_transport_exclusion=True,
                replay_numeric_results_exact=True, receipt_hashes=digests,
                transport_only_catalog_receipts=transports, formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing timing study receipts")
    with TemporaryDirectory(prefix="physical_timing_", dir=HERE.parent) as work:
        scratch = Path(work)
        study(scratch)
        if args.verify:
            save(HERE / "verification.json", verification(HERE, scratch))
        else:
            for name in OUTPUTS:
                (scratch / name).replace(HERE / name)


if __name__ == "__main__":
    main()

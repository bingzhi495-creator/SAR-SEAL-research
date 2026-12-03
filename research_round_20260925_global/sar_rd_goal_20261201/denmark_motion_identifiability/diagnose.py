"""October SAR motion scales and range-history ambiguity; no locator or I/Q inputs."""
import argparse
from datetime import datetime, timezone
import json
from math import asin, cos, pi, radians, sin, sqrt
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
UTC = datetime(2024,10,26,5,8,54,tzinfo=timezone.utc)
ORBIT = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
         "S1A_OPER_AUX_POEORB_OPOD_20241115T070633_V20241025T225942_20241027T005942.EOF")
C = 299_792_458.
PULSES = (64, 128, 256, 1410)
SNR_DB = (0, 10, 20)
WGS84_A = 6_378_137.
WGS84_B = 6_356_752.314245


def speed_altitude():
    """Read leading EDF orbital metadata through the two needed 10 s state vectors."""
    cap = 2_000_000
    grabbed = 0
    state = b""
    nearest = []
    with requests.get(ORBIT, headers={"Range": f"bytes=0-{cap-1}", "Accept-Encoding": "identity"},
                      stream=True, timeout=(10,30)) as resp:
        resp.raise_for_status()
        expected = re.fullmatch(r"bytes 0-([0-9]+)/(\d+)", resp.headers.get("Content-Range",""))
        assert resp.status_code == 206 and expected
        for block in resp.iter_content(chunk_size=32768):
            grabbed += len(block)
            assert grabbed <= cap
            state += block
            nodes = list(re.finditer(b"<OSV>.*?</OSV>", state, re.DOTALL))
            for node in nodes:
                row = ET.fromstring(node.group())
                stamp = datetime.fromisoformat(row.findtext("UTC").removeprefix("UTC=")).replace(tzinfo=timezone.utc)
                if abs((stamp - UTC).total_seconds()) <= 12:
                    vec = np.array([float(row.findtext(key)) for key in ("X","Y","Z","VX","VY","VZ")])
                    nearest.append((stamp, vec))
            if nodes:
                state = state[nodes[-1].end():]
            if len(nearest) >= 2 and min(n[0] for n in nearest) <= UTC <= max(n[0] for n in nearest):
                break
    older = max((s for s in nearest if s[0] <= UTC), key=lambda row: row[0])
    newer = min((s for s in nearest if s[0] >= UTC), key=lambda row: row[0])
    ratio = (UTC - older[0]) / (newer[0] - older[0])
    X, Y, Z, vx, vy, vz = older[1] + ratio * (newer[1] - older[1])
    e2 = 1 - (WGS84_B / WGS84_A)**2
    p = np.hypot(X,Y)
    latitude = np.arctan2(Z, p * (1-e2))
    for _ in range(8):
        N = WGS84_A / np.sqrt(1-e2*np.sin(latitude)**2)
        latitude = np.arctan2(Z+N*e2*np.sin(latitude),p)
    elevation = p / np.cos(latitude) - N
    east = np.array([-Y/p,X/p,0.])
    north = np.array([-np.sin(latitude)*X/p,-np.sin(latitude)*Y/p,np.cos(latitude)])
    v = np.array([vx,vy,vz])
    speed = np.linalg.norm(v)
    horizontal = np.linalg.norm([v@east,v@north])
    return dict(orbit_public_url=ORBIT, fetched_bytes=grabbed, state_times_utc=[older[0].isoformat(),newer[0].isoformat()],
                evaluation_utc=UTC.isoformat(), ecef_speed_mps=float(speed), local_horizontal_speed_mps=float(horizontal),
                approximate_ellipsoidal_height_m=float(elevation))


def timebase(n, pri):
    return (np.arange(n) - (n-1)/2) * pri


def local_bounds(n, pri, wave, slant, velocity):
    t = timebase(n, pri)
    p2 = t*t - (t*t).mean()
    fm_slope = 4*velocity/(wave*slant)
    return dict(pulses=n, observed_span_ms=1000*(n-1)*pri, dft_spacing_hz=1/(n*pri),
                los_velocity_mps_per_dft_bin=wave/(2*n*pri),
                apparent_position_m_per_dft_bin=slant/velocity*wave/(2*n*pri),
                conditional_curvature_hz_per_s_per_along_mps=fm_slope,
                ideal_complex_sample_crlb=[
                dict(snr_db=snr,
                     doppler_sd_hz=float(sd_f := 1/(sqrt(2*10**(snr/10))*2*pi*np.linalg.norm(t))),
                     conditional_los_sd_mps=sd_f*wave/2,
                     conditional_along_position_sd_m=sd_f*wave/2*slant/velocity,
                     fm_rate_sd_hz_per_s=float(sd_fm := 1/(sqrt(2*10**(snr/10))*pi*np.linalg.norm(p2))),
                     conditional_along_speed_sd_mps=sd_fm/fm_slope)
                for snr in SNR_DB])


def ambiguity_family(pri, slant, speed, alt, wave):
    horizontal = sqrt(slant**2-alt**2)
    results = {}
    for n in (64, 256, 1410):
        t = timebase(n, pri)
        fixed = np.sqrt(alt**2 + (speed*t)**2 + horizontal**2)
        for v in (-5., -3., 3., 5.):
            alpha = asin(-v/speed)
            point = np.array([-sin(alpha)*horizontal, cos(alpha)*horizontal])
            boat_v = np.array([speed*(1-cos(alpha)), v])
            platform = np.outer(t,[speed,0.])
            r = np.sqrt(alt**2 + ((point+np.outer(t,boat_v)-platform)**2).sum(axis=1))
            difference = r-fixed
            row = results.setdefault(str(v), dict(initial_alongtrack_m=float(point[0]),
                speed_mps=float(np.linalg.norm(boat_v)),
                true_initial_los_velocity_mps=float(point@boat_v/slant), per_window={}))
            row["per_window"][n] = dict(max_abs_two_way_range_error_m=float(2*np.abs(difference).max()),
                                       max_abs_phase_cycles=float(2*np.abs(difference).max()/wave))
    assert max(q["max_abs_two_way_range_error_m"] for row in results.values()
               for q in row["per_window"].values()) < 1e-8
    return results


def gaussian_shift(phase_cycles, n, pri, snr_db):
    """Optimistic known template test after projecting the unknown phase/linear slope."""
    from scipy.special import ndtr
    t = timebase(n, pri)
    p2 = t*t - (t*t).mean()
    q = phase_cycles*p2/np.max(np.abs(p2))
    # For deterministic means plus CN(0,1), equal-prior error = Q(||m1-m0||/sqrt(2)).
    squared_distance = 10**(snr_db/10)*float(np.sum(np.abs(np.exp(2j*pi*q)-1)**2))
    return float(ndtr(sqrt(squared_distance/2)))


def phase_experiment(pri, affine_max):
    """A smooth quadratic phase scaled to the earlier reported median envelopes."""
    tests = {}
    for n in (64, 256, 1410):
        scale = affine_max[64] * (n-1)**2 / (64-1)**2 if n == 256 else affine_max[n]
        tests[n] = dict(post_affine_max_cycles=scale, source="hypothetical_quadratic_rescale_64" if n == 256
                        else "published_median_max_residual_used_as_a_quadratic_envelope",
                        optimal_correct_decision_if_templates_known={s: gaussian_shift(scale,n,pri,s) for s in SNR_DB})
    return tests


def independent_cue_scales(pri, wave, slant, vel):
    # The steering rate and antenna length are the published IW3 example, not
    # an angle/time intercept calibration for these seven acquisition segments.
    steering = 1.3974408
    length = 12.3
    sweep = vel + slant*radians(steering)
    beam = dict(example_IW3_steering_deg_s=steering, along_beam_sweep_mps=sweep,
                one_way_uniform_aperture_power_fwhm_ms=1e3*.886*wave/length*slant/sweep,
                modeled_time_for_120m_ms=1e3*120/sweep, modeled_PRI_steps_for_120m=120/sweep/pri,
                modeled_time_for_406m_ms=1e3*406/sweep, modeled_PRI_steps_for_406m=406/sweep/pri)
    wake = {}
    for angle in (15, 30, 45, 60):
        theta = radians(angle)
        # Illustrative independent errors for visible wake line, heading, and
        # hull ground range; 500 m extrapolation from visible wake to hull.
        spread = sqrt(30**2+(500*radians(3))**2+(15*cos(theta))**2)/abs(sin(theta))
        wake[angle] = dict(single_sd_alongtrack_m=spread, gaussian_90pct_half_width_m=1.645*spread)
    return dict(ideal_beam_envelope_scale=beam, illustrative_wake_accuracy=wake)


def run(orbit):
    old = json.loads((PUBLIC/"october_motion_diagnostic/physical.json").read_text(encoding="utf-8"))
    residual = json.loads((PUBLIC/"single_pass_motion_identifiability/results.json").read_text(encoding="utf-8"))
    ref = residual["summary"]["positive"]
    phase = {64:ref["actual_64"]["phase_cycles_after_removing_line"][0],
             1410:ref["full_measured_burst"]["phase_cycles_after_removing_line"][0]}
    pri = old["burst_timing"]["pri_s"]["median"]
    wave = C/old["source_carrier_hz"]
    slant = old["equations"]["slant_km"]["median"]*1000
    vel, alt = orbit["local_horizontal_speed_mps"], orbit["approximate_ellipsoidal_height_m"]
    timing = [local_bounds(n,pri,wave,slant,vel) for n in PULSES]
    congruence = ambiguity_family(pri,slant,vel,alt,wave)
    sep = congruence["5.0"]["initial_alongtrack_m"]-congruence["-5.0"]["initial_alongtrack_m"]
    return dict(source_orbit=orbit, measured_public_aggregates=dict(pri_s=pri,wavelength_m=wave,
                slant_range_m_median=slant,actual_64_median_residual_hz_p95=ref["actual_64"]["delta_frequency_hz_p95"][0],
                full_burst_median_residual_hz_p95=ref["full_measured_burst"]["delta_frequency_hz_p95"][0]),
                local_doppler_and_curvature=timing, flat_orbit_ambiguity=congruence,
                opposing_five_mps_initial_position_separation_m=sep,
                los_speed_mps_equivalent_to_120m_position=120*vel/slant,
                los_speed_mps_equivalent_to_200m_position=200*vel/slant,
                los_speed_mps_equivalent_to_240m_position=240*vel/slant,
                rank_of_linear_doppler_fisher_for_along_position_and_los_velocity=1,
                specified_template_quadratic_in_independent_noise=phase_experiment(pri,phase),
                independent_cue_scales=independent_cue_scales(pri,wave,slant,vel),
                no_radar_science_or_locator_records_read=True, vessel_motion_inference_scored=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results.json")
    options = parser.parse_args()
    options.output.write_text(json.dumps(run(speed_altitude()),indent=2,allow_nan=False)+"\n",encoding="utf-8")

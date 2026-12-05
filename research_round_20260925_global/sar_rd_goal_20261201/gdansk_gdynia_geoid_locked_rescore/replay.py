"""Freeze independently sourced sea-normal height tracks and replay the same IQ blocks."""

from hashlib import sha256
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from scipy.signal import fftconvolve
import zstandard


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "gdansk_gdynia_native_geometry"
GEOID = HERE.parent / "gdansk_gdynia_geoid_sensitivity"
RANGE_OFFSETS = np.arange(-96,97)
SHIFT = (-8,8)
PULSES = 64


def record(path):
    body = path.read_bytes()
    return json.loads(body),sha256(body).hexdigest()


def write(name,value):
    data = (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf-8")
    (HERE/name).write_bytes(data)
    return sha256(data).hexdigest()


def preregister(main, hulls, prod, planned):
    baseline, old_report_hash = record(OLD/"receipt.json")
    geo, correction_hash = record(GEOID/"receipt.json")
    old_lock, old_geometry_hash = record(OLD/"LOCK.json")
    if baseline["lock_sha256"]!=old_geometry_hash:
        raise ValueError("Published first-pass lock does not match the baseline receipt")
    shifts = {x["group"]:x for x in geo["sensitivity"]}
    groups = []
    for existing, before, prior in zip(planned,old_lock["geometry"],baseline["measured"],strict=True):
        rec,_,times,header,old_ranges,old_lags = existing
        group = rec["group"]
        if (group,rec["absolute_rows"],rec["chunk_columns"],rec["acquisition_utc"]) != (
            prior["group"],before["absolute_rows"],before["chunk_columns"],before["acquisition_utc"]):
            raise ValueError("This analysis cannot change the first-pass window or range chunks")
        hull = hulls[main["GROUPS"][group][1]]
        x,y = hull.centroid.x,hull.centroid.y
        ref = shifts[group]
        central_height = ref["height_anomaly_m"]
        cart = main["xyz"](x,y,central_height)
        ranges, _ = main["two_way"](prod["orbit"],cart,times-header["rank"]*header["pri"])
        shift = ranges-old_ranges[0]
        delta = shift/rec["slant_sample_spacing_m"]
        bounds = ref["shifted_range_samples"]
        if delta.min()<bounds[0]-.001 or delta.max()>bounds[1]+.001:
            raise ValueError("Exact pulse reprojection disagrees with the independent datum diagnostic")
        cy,cx = rec["chunk_shape"]
        new_lags = old_lags[0]+delta
        valid_columns = len(before["chunk_columns"])*cx-before["chirp_length"]+1
        if new_lags.min()+RANGE_OFFSETS.min()<1 or new_lags.max()+RANGE_OFFSETS.max()+1>=valid_columns:
            raise ValueError("Height-corrected controls would require new range chunks")
        phase_factor = 4*np.pi*prod["carrier"]/main["C"]
        baseline_phase = phase_factor*(old_ranges[0]-old_ranges[0,0])
        correction_phase = phase_factor*(ranges-ranges[0])
        groups.append(dict(group=group, selected_absolute_rows=before["absolute_rows"],
                     row_chunk=before["row"], chunk_shape=[cy,cx], expected_chunks=prior["echo_receipts"],
                     centres_wgs84_ellipsoidal_height_m=[0.,central_height], predicted_range_shift_samples=
                     [float(delta.min()),float(delta.max())],
                     baseline_fractional_column=old_lags[0].tolist(), corrected_fractional_column=new_lags.tolist(),
                     baseline_phase_radians=baseline_phase.tolist(), corrected_phase_radians=correction_phase.tolist(),
                     pulse_chirp=dict(samples=before["chirp_length"],sample_hz=main["FS"],
                         start_frequency_hz=header["tx_pulse_start_freq"],slope_hz_per_second=header["tx_ramp_rate"],
                         pri_seconds=header["pri"])))
    lock = dict(prior_geometry_sha256=old_geometry_hash,first_result_sha256=old_report_hash,
                independent_height_result_sha256=correction_hash,carrier_hz=prod["carrier"],groups=groups,
                corrected_center_policy="Zero normal height plus independent published quasi-geoid anomaly",
                centre_offsets_chosen_from_echo=False,range_control_absolute_offsets_samples=[48,96],
                doppler_control_offsets_bins=list(SHIFT),new_wave_blocks_prelocked=sum(len(x["expected_chunks"]) for x in groups))
    return write("LOCK.json",lock)


def read_chunk(expected, shape):
    size = expected["bytes"]
    if size>400_000 or not expected["url"].startswith("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"):
        raise ValueError("Unexpected public waveform object")
    with requests.get(expected["url"],headers={"Accept-Encoding":"identity"},auth=lambda r:r,
                      timeout=(7,13),stream=True) as response:
        response.raise_for_status()
        payload = response.raw.read(size+1)
    digest = sha256(payload).hexdigest()
    if len(payload)!=size or digest!=expected["sha256"]:
        raise ValueError("Waveform bytes disagree with the original matched read")
    exact = zstandard.ZstdDecompressor().decompress(payload,max_output_size=np.prod(shape).item()*8)
    return np.frombuffer(exact,dtype="<c8").reshape(shape),dict(url=expected["url"],bytes=size,sha256=digest)


def compare(rc, columns, phases, window):
    x = np.asarray(columns)[:,None]+RANGE_OFFSETS
    sample = np.floor(x).astype(int)
    index = np.arange(PULSES)[:,None]
    if sample.min()<0 or sample.max()+1>=rc.shape[1]:
        raise ValueError("Preregistered clock and range track left supported range cells")
    fraction = x-sample
    z = rc[index,sample]*(1-fraction)+rc[index,sample+1]*fraction
    w = window[:,None]/window.sum()
    phase = np.asarray(phases)[:,None]
    aligned = z*np.exp(1j*phase)
    power = np.abs((aligned*w).sum(axis=0))**2
    flanks = np.median(power[np.abs(RANGE_OFFSETS)>=48])
    centre = power[96]
    off = [float(abs(np.sum(aligned[:,96]*w[:,0]*np.exp(-2j*np.pi*b*np.arange(PULSES)/PULSES)))**2) for b in SHIFT]
    return dict(centre_over_range_flanks_db=float(10*np.log10(centre/flanks)),
                centre_over_minus_plus_8_bins_db=[float(10*np.log10(centre/u)) for u in off])


def score_group(item, baseline):
    shape = item["chunk_shape"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = list(pool.map(lambda row:read_chunk(row,shape),item["expected_chunks"]))
    start = item["selected_absolute_rows"][0]%shape[0]
    iq = np.hstack([a[start:start+PULSES] for a,_ in verified]).astype(np.complex128)
    chirp = item["pulse_chirp"]
    n = chirp["samples"]
    t = np.arange(n)/chirp["sample_hz"]
    tx = np.exp(2j*np.pi*(chirp["start_frequency_hz"]*t+.5*chirp["slope_hz_per_second"]*t*t))/np.sqrt(n)
    rc = fftconvolve(iq,tx[None,::-1].conj(),axes=1,mode="valid")
    w = np.hanning(PULSES)
    rd = np.fft.fft(rc*w[:,None],axis=0,norm="ortho")
    check = float(abs(np.vdot(tx,iq[17,47:47+n])-rc[17,47])/np.max(abs(rc)))
    fft_check = float(abs(np.dot(rc[:,47]*w,np.exp(-2j*np.pi*21*np.arange(PULSES)/PULSES))/np.sqrt(PULSES)
                          -rd[21,47])/np.max(abs(rd)))
    if not np.isfinite(rd).all() or not np.isfinite(iq).all() or max(check,fft_check)>1e-11:
        raise ValueError("Exact replay failed independent numeric consistency check")
    earlier = compare(rc,item["baseline_fractional_column"],item["baseline_phase_radians"],w)
    prior = np.array([baseline["center_over_range_flanks_db"],*baseline["center_over_minus_plus_8_bin_db"]])
    repeat = np.array([earlier["centre_over_range_flanks_db"],*earlier["centre_over_minus_plus_8_bins_db"]])
    difference = float(np.max(np.abs(prior-repeat)))
    if difference>1e-10:
        raise ValueError("Previously reported centre/control effect failed exact replay")
    new = compare(rc,item["corrected_fractional_column"],item["corrected_phase_radians"],w)
    return dict(group=item["group"],baseline_replayed=earlier,geoid_corrected=new,baseline_max_replay_error_db=difference,
                shape=list(rd.shape),numeric_relative_errors=[check,fft_check],chunks=[y for _,y in verified])


def run():
    lock,digest = record(HERE/"LOCK.json")
    prior,prior_sha = record(OLD/"receipt.json")
    _,old_lock_sha = record(OLD/"LOCK.json")
    _,geo_sha = record(GEOID/"receipt.json")
    if (lock["first_result_sha256"],lock["prior_geometry_sha256"],lock["independent_height_result_sha256"]) != (
        prior_sha,old_lock_sha,geo_sha):
        raise ValueError("Original public evidence receipts changed")
    if lock["new_wave_blocks_prelocked"]!=7 or sum(r["bytes"] for g in lock["groups"] for r in g["expected_chunks"])>2_500_000:
        raise ValueError("Waveform replay must remain inside the bound seven blocks")
    results = [score_group(group,baseline) for group,baseline in zip(lock["groups"],prior["measured"],strict=True)]
    size = sum(c["bytes"] for group in results for c in group["chunks"])
    write("receipt.json",dict(lock_sha256=digest,matched_original_public_waveform_bytes=size,
               extra_remote_geometry_bytes=0,score=results,site_count=2,
               independently_verified_exact_time_objects=0,formal_detection_metrics_computed=False))


if __name__ == "__main__":
    run()

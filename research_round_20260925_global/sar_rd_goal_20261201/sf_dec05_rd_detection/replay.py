"""Freeze a bounded public Umbra short-window search, then replay independent references."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.ndimage import convolve
from scipy.spatial.distance import cdist
import shapely

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / n) for n in ("sf_dec05_beam_mask", "sf_dec05_supported_refs",
                                      "public_motion_rd_transfer", "charleston_native_rd_trial")]
from beam_mask import load_beam
from check_support import BoundedMetadata, FX_BINS, PULSES, admissible_window, eligible
from measure import alerts, spectrum_at
from probe import read_signal
from rules import match_count
from sample import C, calculate, metadata, pvp_array
from water_pair import WATER, SCENES, ROOT as ARCHIVE, WaterMask, mapped_water, projected, read_pass, radar_identity

CASE = "sf_dec05"
GRID = 24.
THRESHOLD = 4.
RING_MIN = 36
RING = np.ones((13, 13), dtype=int)
RING[4:9, 4:9] = 0
RADII = (120, 200, 240)
EXPECTED = 5
SOURCE_SCOPE = "public_umbra_fx_short_window"
TO_ECEF = Transformer.from_crs(32610, 4978, always_xy=True)
TO_UTM = Transformer.from_crs(4326, 32610, always_xy=True)
OUTPUTS = ("lock.json", "results.json")


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(content, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def write_verification(path, proof):
    if not path.exists():
        write(path, proof)
    elif read(path) != proof:
        raise ValueError("Stored verification receipt does not match the fresh check")


def bind():
    old = read(ROOT / "independent_sf_fx64_probe" / "sf_fx64_probe.json")
    source = next(item for item in old["outcomes"] if item["scene"] == CASE)
    known = read(ROOT / "sf_dec05_supported_refs" / "result.json")
    reader = BoundedMetadata(source["official_cphd"])
    reader.session.trust_env = False
    try:
        meta = metadata(reader)
        _, xml, blocks, sign, signal = meta
        nvec = int(xml.findtext("Data/Channel/NumVectors"))
        first = nvec // 2 - 128
        channel, raw = pvp_array(reader, meta, first, 256)
        width = int(channel.findtext("NumSamples"))
        index, pvp, offsets, check = admissible_window(raw, first, width, *blocks["SIGNAL"],
                                                       int(channel.findtext("SignalArrayByteOffset")))
        ranges = [int(offsets.min()), int(offsets.max()) + FX_BINS*8 - 1]
        epoch = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        clock = [epoch + timedelta(seconds=float(pvp["TxTime"][i])) for i in (0, -1)]
        clock_text = [t.isoformat() for t in clock]
        if (signal != "CF8" or reader.etag != known["source_etag"] or width != source["raw_samples_per_pulse"]
                or index != source["first_vector"] or ranges != source["first_last_read_bytes"]
                or clock_text != known["exact_window_tx_times_utc"] or check["n"] != FX_BINS
                or check["valid_flags"] != PULSES):
            raise ValueError("Exact short-window identity no longer matches the previous waveform and reference scope")
        z = read_signal(reader.url, reader.etag, reader.size, offsets)
        if z.shape != (PULSES, FX_BINS) or not np.isfinite(z).all() or not z.real.any() or not z.imag.any():
            raise ValueError("Bound interval does not contain complete complex samples")
        data = z * pvp.get("AmpSF", np.ones(PULSES))[:, None]
        receipt = dict(metadata_bytes=reader.total_read, actual_signal_bytes=z.size*8, source_etag=reader.etag,
                       cphd_url=reader.url, vectors=[int(index), int(index + PULSES - 1)],
                       first_last_exact_bytes=ranges, frequencies_per_vector=FX_BINS,
                       tx_utc=clock_text, raw_complex_values_sha256=sha256(z.astype("<c16").tobytes()).hexdigest())
        return data, pvp, sign, clock, receipt
    finally:
        reader.close()


def geometry(points, params, carrier, sign):
    stamp = params["TxTime"] - params["TxTime"].mean()
    fit = stamp / (stamp @ stamp)
    tx, rx, srp = (params[k] for k in ("TxPos", "RcvPos", "SRPPos"))
    origin = np.linalg.norm(tx - srp, axis=-1) + np.linalg.norm(rx - srp, axis=-1)
    values = np.empty((4, len(points)))
    for offset in range(0, len(points), 512):
        part = slice(offset, offset + 512)
        point = points[part, None, :]
        delays = (np.linalg.norm(tx - point, axis=-1) + np.linalg.norm(rx - point, axis=-1) - origin) / C
        values[:, part] = (sign * carrier * (delays @ fit), delays.mean(axis=1),
                           delays.min(axis=1), delays.max(axis=1))
    return values


def inside_spectrum(f, lo, hi, delays, bands, reflected):
    margin_t = delays[1] - delays[0]
    margin_f = bands[1] - bands[0]
    f_low, f_high = bands[0] + margin_f, bands[-1] - margin_f
    valid = (lo >= delays[0] + margin_t) & (hi <= delays[-1] - margin_t) & (f >= f_low) & (f <= f_high)
    if reflected:
        valid &= (-f >= f_low) & (-f <= f_high)
    return valid


def image_scope(foot, inset):
    sea = projected(foot).intersection(inset)
    lower_x, lower_y, upper_x, upper_y = sea.bounds
    x = np.arange(np.floor(lower_x / GRID), np.ceil(upper_x / GRID), dtype=int)
    y = np.arange(np.floor(lower_y / GRID), np.ceil(upper_y / GRID), dtype=int)
    left, bottom = np.meshgrid(GRID * x, GRID * y)
    cells = shapely.box(left, bottom, left + GRID, bottom + GRID)
    wet = shapely.covers(sea, cells)
    if not wet.any():
        raise ValueError("No wholly interior maritime cells")
    xy = np.stack((left + GRID / 2, bottom + GRID / 2), axis=-1)
    shifts = np.array([[0,0],[-1,-1],[-1,1],[1,-1],[1,1]], dtype=float) * GRID / 2
    probes = xy[wet, None, :] + shifts
    xe, ye, ze = TO_ECEF.transform(probes[..., 0], probes[..., 1], np.zeros(probes.shape[:2]))
    xyz = np.stack((xe, ye, ze), axis=-1)
    return xy, wet, xyz, float(sea.area / 1.e6)


def local_score(power, valid):
    if power.shape != valid.shape or not np.isfinite(power[valid]).all() or np.any(power[valid] <= 0.):
        raise ValueError("Local statistics require positive finite valid power")
    log_power = np.zeros(power.shape)
    log_power[valid] = 10 * np.log10(power[valid])
    if valid.any():
        log_power[valid] -= np.median(log_power[valid])
    counts = convolve(valid.astype(np.int32), RING, mode="constant")
    n = np.maximum(counts, 1)
    mean = convolve(log_power, RING, mode="constant") / n
    variance = np.maximum(convolve(log_power**2, RING, mode="constant") / n - mean**2, 0)
    keep = valid & (counts >= RING_MIN) & (variance > 1.e-12)
    scores = np.full(power.shape, -np.inf)
    scores[keep] = (log_power[keep] - mean[keep]) / np.sqrt(variance[keep])
    return scores


def scan(z, pvp, sign, xy, wet, xyz, beam, *, common=None):
    support = np.ones((len(xyz),5), dtype=bool)
    fields = {}
    middle = len(z)//2
    for label, sl in (("full",slice(None)), ("early",slice(0,middle)), ("late",slice(middle,None))):
        params = {key: value[sl] for key, value in pvp.items()}
        spectrum = calculate(sign, z[sl], params)
        delays = 2. * spectrum["relative_range_m"] / C
        bands = spectrum["doppler_hz"]
        f,d,lo,hi = geometry(xyz.reshape(-1,3), params, spectrum["centered_carrier_hz"], sign)
        support &= inside_spectrum(f,lo,hi,delays,bands,label=="full").reshape(-1,5)
        fc,dc = f[::5],d[::5]
        fields[label] = spectrum_at(spectrum["power"], fc, dc, bands, delays)
        if label == "full":
            fields["opposite"] = spectrum_at(spectrum["power"], -fc, dc, bands, delays)
            bin_hz = bands[1]-bands[0]
            rd_shape = list(spectrum["power"].shape)
            sign_separation_bins = abs(2*fc)/bin_hz

    admitted = support.all(axis=1)
    for field in fields.values():
        admitted &= np.isfinite(field) & (field>0.)
    measured = np.zeros(wet.shape, bool)
    measured[wet] = admitted
    scores = {}
    for name, field in fields.items():
        grid = np.zeros(wet.shape)
        grid[wet] = field
        scores[name] = local_score(grid, measured)
    common_core = measured & np.logical_and.reduce([np.isfinite(field) for field in scores.values()])
    if common is not None:
        common_core &= common
    values = {"static_rd":scores["full"], "opposite_rd":scores["opposite"],
              "repeat_halves":np.minimum(scores["early"],scores["late"])}
    scopes = {"geometry":common_core}
    model_summary = {}
    if beam is not None:
        gain_at_vertices = beam.gain_min(xyz.reshape(-1,3)).reshape(-1,5)
        if not beam.range_mask(xyz[common_core[wet]]).all() or not np.isfinite(gain_at_vertices).all():
            raise ValueError("Independent beam model disagrees with observed range or required gain coverage")
        for threshold in (-3,-6):
            gate = np.zeros(wet.shape, dtype=bool)
            gate[wet] = np.min(gain_at_vertices, axis=1) >= threshold
            scopes[f"model_{abs(threshold)}db"] = common_core & gate
        model_summary["model_min_gain_at_cells_db_p10_p50_p90"] = np.quantile(
            gain_at_vertices.min(axis=1),[.1,.5,.9]).tolist()
    banks = {}
    summaries = {}
    for scope, use in scopes.items():
        if use.any():
            banks[scope] = {name:alerts(np.where(use, v, -np.inf),use,xy) for name,v in values.items()}
        else:
            banks[scope] = {name:np.empty((0,3)) for name in values}
        summaries[scope] = dict(grid_cells=int(use.sum()), area_km2=float(use.sum() * GRID**2 / 1.e6),
                                alerts={name:dict(positive_peaks_after_nms=len(a),
                                                  at_z4=int(np.count_nonzero(a[:,0]>=THRESHOLD)))
                                        for name,a in banks[scope].items()})
    details = dict(whole_nominal_water_cells=int(wet.sum()), common_spectral_geometry_cells=int(measured.sum()),
                   less_than_one_bin_true_wrong_frequency=int(np.count_nonzero(sign_separation_bins[common_core[wet]]<1.)),
                   full_rd_shape=rd_shape, **model_summary)
    return banks, scopes, summaries, details


def anonymous_bank_digest(banks, scopes, xy):
    h=sha256()
    for label, mask in scopes.items():
        h.update(label.encode("ascii"))
        h.update(xy[mask].astype("<f8").tobytes())
        for name, alarms in banks[label].items():
            h.update(name.encode("ascii"))
            h.update(alarms.astype("<f8").tobytes())
    return h.hexdigest()


def distances_to_alerts(reference, alarms):
    return np.array([cdist(group, alarms[:, 1:]).min(axis=0) for group in reference]) if reference else np.empty((0,len(alarms)))


def largest_match_and_first(distance, radius, goal):
    full=match_count(distance,radius)
    if full<goal:
        return full,None
    lo,hi=1,distance.shape[1]
    while lo<hi:
        mid=(lo+hi)//2
        if match_count(distance[:,:mid],radius)>=goal:
            hi=mid
        else:
            lo=mid+1
    return full,lo


def summarize_matches(groups, alarms):
    distance=distances_to_alerts(groups, alarms)
    report={}
    for radius in RADII:
        budget_tables={}
        for name,num in (("z4",int(np.count_nonzero(alarms[:,0]>=THRESHOLD))), ("cap5",5), ("cap20",20)):
            sub=distance[:,:num]
            hit=match_count(sub,radius)
            no_reference=int(np.count_nonzero(np.all(sub>radius,axis=0)))
            budget_tables[name]=dict(alerts=sub.shape[1], matches=hit, without_eligible_reference=no_reference,
                                     duplicate_or_competing_reference=int(sub.shape[1]-hit-no_reference))
        max_hits,first=largest_match_and_first(distance,radius,goal=4)
        report[str(radius)] = dict(fixed_workpoints=budget_tables, all_locked_peaks_maximum_matches=max_hits,
                                  first_prefix_with_4_matches=first)
    return report


def within_grid(points, mask, xy):
    grid0=xy[0,0]
    col,row=np.floor((points-grid0+GRID/2)/GRID).astype(int).T
    legal=(row>=0)&(col>=0)&(row<mask.shape[0])&(col<mask.shape[1])
    flags=np.zeros(len(row),bool)
    flags[legal]=mask[row[legal],col[legal]]
    return flags


def evaluate_reference(tracks, footprint, inset, clock, xy, masks, banks):
    refs=eligible(tracks,footprint,WaterMask(inset),clock)
    if len(refs)!=EXPECTED:
        raise ValueError("Independent short-window reference count differs from previous admission")
    transformed=[]
    for roles in refs:
        coords=np.array([xy for xy,_ in roles])
        coords=np.column_stack(TO_UTM.transform(*coords.T))
        speed=np.array([moving for _,moving in roles],dtype=bool)
        transformed.append((coords,speed))
    by_scope={}
    for scope,mask in masks.items():
        groups=[]
        moving=0
        for points,speed in transformed:
            eligible_positions=within_grid(points,mask,xy)
            if eligible_positions.any():
                groups.append(points[eligible_positions])
                moving+=int((speed & eligible_positions).any())
        by_scope[scope]=dict(original_inset_reference_count=EXPECTED,
                             covered_references=len(groups), covered_moving_references=moving,
                             summaries={name:summarize_matches(groups,alerts) for name,alerts in banks[scope].items()})
    return by_scope


def study(target):
    job,stem=SCENES[CASE]
    identity_url=ARCHIVE + f"{job}/{stem}/{stem}"
    with ThreadPoolExecutor(4) as pool:
        rf=pool.submit(bind)
        region=pool.submit(radar_identity,identity_url)
        shore=pool.submit(mapped_water,("california_cusp",WATER["california_cusp"]))
        ant=pool.submit(load_beam)
        z,pvp,sign,clock,readback=rf.result()
        footprint,_,radar=region.result()
        _,shore_receipt,_,inset=shore.result()
        beam=ant.result()
    if inset is None or readback["cphd_url"]!=radar["cphd"]:
        raise ValueError("Source or official shoreline changed")
    if (beam.metadata["etag"] != readback["source_etag"]
            or not np.array_equal(beam.pvp["TxTime"], pvp["TxTime"])
            or not np.array_equal(beam.tx.position, pvp["TxPos"])
            or not np.array_equal(beam.rx.position, pvp["RcvPos"])):
        raise ValueError("Beam trajectories and science window differ")
    xy,wet,xyz,area=image_scope(footprint,inset)
    banks,masks,summaries,detail=scan(z,pvp,sign,xy,wet,xyz,beam)
    digest=anonymous_bank_digest(banks,masks,xy)
    lock_path=target/"lock.json"
    lock=dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(), source_scope=SOURCE_SCOPE,
              scores_frozen_before_reference=True, searched_grid_step_m=GRID, z_threshold=THRESHOLD,
              relative_model_threshold_db=[-3,-6], nominal_chart_inset_area_km2=area,
              shortlist_counts=[5,20], one_to_one_radii_m=list(RADII), candidate_and_mask_sha256=digest,
              source=readback, shoreline=shore_receipt, antenna_model=beam.metadata,
              areas_and_alert_counts=summaries,
              phases_and_support=detail, antenna_model_reference_frequency_only=True,
              independent_illumination_measured=False, formal_confirmation_scored=False)
    write(lock_path,lock)
    print("Frozen ground support and alarm banks before independent positions.", [(k,v["grid_cells"]) for k,v in summaries.items()],flush=True)
    lock_hash=sha256(lock_path.read_bytes()).hexdigest()
    _,_,truth_footprint,_,reference_info,tracks=read_pass(CASE)
    if not truth_footprint.equals_exact(footprint, tolerance=1.e-10):
        raise ValueError("Scoring footprint differs from the locked footprint")
    by_scope=evaluate_reference(tracks,footprint,inset,clock,xy,masks,banks)
    if lock_hash!=sha256(lock_path.read_bytes()).hexdigest() or digest!=anonymous_bank_digest(banks,masks,xy):
        raise ValueError("Candidate bank changed during reference scoring")
    write(target/"results.json",dict(lock_sha256=lock_hash, candidate_and_mask_sha256=digest,
                                     alternate_sensor_reference_scored=True, formal_confirmation_scored=False,
                                     total_false_alarm_rate_estimable=False, references_transport=reference_info,
                                     by_scope=by_scope, candidate_or_reference_coordinates_persisted=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not args.verify and any((HERE/name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing short-window replay receipt")
    with TemporaryDirectory(prefix="fx_rd_receipts_",dir=HERE.parent) as tmp:
        out=Path(tmp)
        study(out)
        if args.verify:
            checked={}
            for name in OUTPUTS:
                body=(HERE/name).read_bytes()
                if body!=(out/name).read_bytes():
                    raise ValueError(f"Independent short-window receipt mismatch for {name}")
                checked[name]=sha256(body).hexdigest()
            write_verification(HERE/"verification.json",dict(byte_equal=checked,formal_confirmation_scored=False))
        else:
            for name in OUTPUTS:
                (out/name).replace(HERE/name)


if __name__=="__main__":
    main()

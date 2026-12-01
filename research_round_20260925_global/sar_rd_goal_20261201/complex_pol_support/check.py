"""Audit dual-polarization timing, product identity and uncentered local spectral moments."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import re
from xml.etree import ElementTree as ET

import numpy as np


DAYS = ("20200724", "20200824")
PATTERN = re.compile(r"(s1a)-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d+)-([a-f0-9]+)-IW([123])-VD_(\d+)_rescaled\.npy")
GAIN = 1.7 * np.exp(1j * np.deg2rad(37))


def text(node, path):
    answer = node.findtext(path)
    if answer is None or not answer.strip():
        raise ValueError(f"Required annotation field absent: {path}")
    return answer.strip()


def timestamp(value):
    return datetime.fromisoformat(value.rstrip("Z"))


def summarize(values):
    if not values:
        return None
    return dict(min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)))


def choose(study, day, swath):
    directory = study / "later_acquisitions" / day / "private/native"
    source = study / "later_polar_transfer/private" / day / "native_vv"
    records = []
    for path in directory.glob(f"*-vh-{day}*-IW{swath}-VD_*_rescaled.npy"):
        name = PATTERN.fullmatch(path.name)
        if not name:
            raise ValueError("Unexpected published measurement filename")
        key = name[7]
        vv = source / (key + ".npy")
        if not vv.is_file():
            raise ValueError("Published polarizations have different membership")
        records.append((int(key), path, vv, directory / f"DB_OPENSAR_VD_{key}.xml", name))
    records.sort(key=lambda x: x[0])
    if len(records) < 4:
        raise ValueError("Insufficient complete pairs")
    return len(records), [records[i] for i in np.rint(np.linspace(0, len(records)-1, 4)).astype(int)]


def crop(path):
    # Only the geometric prefix; return before object fields if present.
    for direction, node in ET.iterparse(path, events=("start", "end")):
        if direction == "end" and node.tag == "SARProduct":
            product = node.text
        if direction == "end" and node.tag == "SLCSwath":
            swath = node.text
        if direction == "end" and node.tag == "Corner_Coord":
            line = np.fromstring(text(node, "SARData_Line"), sep=" ", dtype=int)
            rg = np.fromstring(text(node, "SARData_Sample"), sep=" ", dtype=int)
            if (line-line[0]).tolist() != [0,0,511,511] or (rg-rg[0]).tolist() != [0,511,511,0]:
                raise ValueError("Unexpected author crop bounds")
            return product, swath, int(line[0])
    raise ValueError("Incomplete geometric prefix")


def block(a):
    # [8 time windows, 32 Doppler bins, 512 range columns] -> 8x8 cells per moment.
    return a.reshape(8, 4, 8, 64, 8)


def moments(x, y):
    axes = (2, 4)
    u, v = block(x), block(y)
    p = np.mean(np.abs(u)**2, axis=axes)
    q = np.mean(np.abs(v)**2, axis=axes)
    cross = np.mean(u * v.conj(), axis=axes)
    out = np.full(cross.shape, np.nan, dtype=np.float64)
    np.divide(np.abs(cross), np.sqrt(p*q), out=out, where=(p>0)&(q>0))
    return p, q, cross, out


def spectrum(a):
    if not np.iscomplexobj(a) or a.ndim!=2 or a.shape[0]<256 or a.shape[1]!=512:
        raise ValueError("Expected rescaled pulse-by-range complex samples")
    if not np.isfinite(a).all():
        raise ValueError("Invalid measured samples")
    start = (len(a)-256)//2
    center = np.asarray(a[start:start+256], dtype=np.complex128)
    return np.fft.fft(center.reshape(8,32,512), axis=1, norm="ortho")


def direct_block_check(vv, vh, fft_covariance, fft_rho):
    """One independent DFT/matrix calculation to verify the axis and conjugation."""
    t = (len(vv)-256)//2 + 3*32
    fourier = np.exp(-2j*np.pi*np.outer(np.arange(8,16),np.arange(32))/32) / np.sqrt(32)
    x = (fourier @ np.asarray(vv[t:t+32,64:72],dtype=np.complex128)).ravel()
    y = (fourier @ np.asarray(vh[t:t+32,64:72],dtype=np.complex128)).ravel()
    power = np.linalg.norm(x)*np.linalg.norm(y)/64
    if power==0:
        return None
    c = np.vdot(y,x)/64
    return float(max(abs(c-fft_covariance[3,1,8])/power,abs(abs(c)/power-fft_rho[3,1,8])))


def compare(x, y, seed):
    raw_vv,raw_vh = x,y
    x, y = spectrum(raw_vv), spectrum(raw_vh)
    p, q, c, paired = moments(x,y)
    ap, aq, ac, rotated = moments(x,y*GAIN)
    _, _, _, shifted = moments(x,np.roll(y,128,axis=2))
    rng = np.random.default_rng(seed)
    phase_control = y * np.exp(2j*np.pi*rng.random(y.shape))
    _, _, _, scrambled = moments(x,phase_control)
    usable = np.isfinite(paired)&np.isfinite(rotated)&np.isfinite(shifted)&np.isfinite(scrambled)
    unit = np.sqrt(p*q)
    metrics = {}
    if np.any(usable):
        for key, v in dict(paired=paired,range_shifted=shifted,phase_randomized=scrambled).items():
            metrics[key] = float(np.median(v[usable]))
        metrics.update(phase_rotation_rho_abs_error=float(np.max(np.abs(paired[usable]-rotated[usable]))),
            complex_cross_transform_error=float(np.max(np.abs((ac[usable]/GAIN.conjugate()-c[usable])/unit[usable]))),
            diagonal_gain_transform_relative_error=float(np.max(np.abs(aq[usable]/abs(GAIN)**2/q[usable]-1))),
            vh_phase_randomized_power_relative_linf=float(np.max(np.abs(np.abs(phase_control)**2-np.abs(y)**2))/np.max(np.abs(y)**2)))
    if np.any(np.isfinite(paired)) and np.nanmax(paired)>1+1e-12:
        raise ValueError("Cauchy-Schwarz bound exceeded")
    if not np.array_equal(ap,p):
        raise ValueError("Untouched VV diagonal changed")
    return metrics, int(usable.sum()), int(np.isfinite(paired).sum()), paired.size, direct_block_check(raw_vv,raw_vh,c,paired)


def verify_safe(annotations, name, swath, first_line):
    """Compare the SLC metadata separately from sample-level metrology."""
    for a, pol in zip(annotations, ("VV","VH")):
        h = a.find("adsHeader")
        actual = [text(h,f) for f in ("missionId","mode","productType","polarisation","swath")]
        if actual != [name[1].upper(),"IW","SLC",pol,"IW"+str(swath)]:
            raise ValueError("Different mission, swath or polarization")
        if int(text(h,"absoluteOrbitNumber"))!=int(name[4]) or int(text(h,"missionDataTakeId"))!=int(name[5],16):
            raise ValueError("Raw orbit or datatake disagrees with focused annotation")
        a0,a1 = (datetime.strptime(name[i],"%Y%m%dt%H%M%S") for i in (2,3))
        if max(a0,timestamp(text(h,"startTime"))) >= min(a1,timestamp(text(h,"stopTime"))):
            raise ValueError("Raw product time does not overlap SLC")
    vv,vh = annotations
    fields = {"focused_start_utc":"adsHeader/startTime","focused_end_utc":"adsHeader/stopTime",
              "slc_range_time_origin":".//imageInformation/slantRangeTime","slc_range_pixel_spacing":".//imageInformation/rangePixelSpacing",
              "slc_azimuth_interval":".//imageInformation/azimuthTimeInterval","lines_per_focused_burst":".//swathTiming/linesPerBurst",
              "range_sampling_rate":".//productInformation/rangeSamplingRate","pulse_interval":".//downlinkValues/pri",
              "downlink_first_sensing_time":".//downlinkInformation/firstLineSensingTime",
              "downlink_last_sensing_time":".//downlinkInformation/lastLineSensingTime",
              "downlink_rx_gain":".//downlinkValues/rxGain",
              "raw_rate_after_decimation":".//downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation",
              "decimation_filter_bandwidth":".//downlinkValues/rangeDecimation/decimationFilterBandwidth",
              "decimation_filter_length":".//downlinkValues/rangeDecimation/filterLength",
              "tx_pulse_duration":".//downlinkValues/txPulseLength","tx_frequency_ramp":".//downlinkValues/txPulseRampRate"}
    same = {key:text(vv,path)==text(vh,path) for key,path in fields.items()}
    # Compare window start and length schedules, including their time tags.
    for tag in ("swst","swl"):
        chain = f".//downlinkValues/{tag}List/{tag}"
        pairs = [[(text(r,"azimuthTime"),text(r,"value")) for r in a.findall(chain)] for a in annotations]
        if not all(pairs):
            raise ValueError("Missing receiving-window schedule")
        same[tag+"_schedule"] = pairs[0]==pairs[1]
    burst_sets = [a.findall(".//swathTiming/burstList/burst") for a in annotations]
    nl = int(text(vv,fields["lines_per_focused_burst"]))
    idx = (first_line-1)//nl
    if idx != (first_line-1+511)//nl:
        raise ValueError("Crop spans more than one focused burst")
    bursts = [bs[idx] for bs in burst_sets]
    for field in ("azimuthTime","sensingTime","firstValidSample","lastValidSample"):
        same["focused_burst_"+field] = text(bursts[0],field).split()==text(bursts[1],field).split()
    delay = [float(text(a,".//referenceReplica/timeDelay")) for a in annotations]
    replica_fields = ["gain/re","gain/im","phaseCoefficients","timeDelay"]
    has_replica = all(np.isfinite(np.fromstring(text(a,".//referenceReplica/"+field),sep=" ")).all()
                      for a in annotations for field in replica_fields)
    has_pg = all(np.isfinite(float(text(a,".//replicaList/replica/"+field)))
                 for a in annotations for field in ("pgProductAmplitude","pgProductPhase"))
    pulse_delta = abs((timestamp(text(bursts[0],"sensingTime"))-timestamp(text(bursts[1],"sensingTime"))).total_seconds())
    channels = [int(text(a,".//downlinkValues/rxChannelId")) for a in annotations]
    return same, dict(
        receiver_ids_vv_vh=channels, pulse_interval_s=float(text(vv,fields["pulse_interval"])),
        slc_range_spacing_m=float(text(vv,fields["slc_range_pixel_spacing"])), slc_range_rate_hz=float(text(vv,fields["range_sampling_rate"])),
        raw_rate_after_decimation_hz=float(text(vv,fields["raw_rate_after_decimation"])),
        abs_vv_vh_slc_reference_replica_delay_difference_ns=abs(delay[0]-delay[1])*1e9,
        max_focused_burst_sensing_time_difference_s=pulse_delta,
        slc_replica_gain_phase_coefficients_delay_present=has_replica,slc_pg_amplitude_phase_present=has_pg)


def summarize_probes(rows):
    scores = [s for s in rows if s]
    return {key:summarize([s[key] for s in scores]) for key in
        ("paired","range_shifted","phase_randomized","phase_rotation_rho_abs_error","complex_cross_transform_error",
         "diagonal_gain_transform_relative_error","vh_phase_randomized_power_relative_linf")} | {
        "paired_minus_shifted_chip_median":summarize([s["paired"]-s["range_shifted"] for s in scores]),
        "paired_minus_phase_randomized_chip_median":summarize([s["paired"]-s["phase_randomized"] for s in scores]),
        "paired_above_shifted_chips":sum(s["paired"]>s["range_shifted"] for s in scores),
        "paired_above_phase_randomized_chips":sum(s["paired"]>s["phase_randomized"] for s in scores)}


def main(study, output):
    report = dict(dates={}, sampled_chips=0, source="publisher rescaled range-compressed NPY; official paired SLC XML",
        chipwise_raw_packet_timestamps_verified=None, differential_gain_applied_to_released_rc_verified=None,
        differential_phase_applied_to_released_rc_verified=None, absolute_polarimetric_accuracy_of_released_rc=None)
    for day in DAYS:
        day_scores = []
        data = dict(swaths={},chips_with_defined_moment=0)
        for swath in (1,2,3):
            total, selected = choose(study,day,swath)
            checks, heights, scores, instruments, support = Counter(), [], [], [], []
            annotation_product = None
            for j, (_, vh, vv, xml, name) in enumerate(selected):
                product, xml_swath, first_line = crop(xml)
                if xml_swath!=str(swath) or not re.fullmatch(r"S1A_IW_SLC__1SDV_"+day+r"T\d{6}_"+day+r"T\d{6}_\d{6}_[A-F0-9]{6}_[A-F0-9]{4}",product):
                    raise ValueError("Inconsistent focused product in author XML")
                if annotation_product is None:
                    annotation_product = product
                    annotations = [ET.parse(study/"engineering_local"/folder/product/f"IW{swath}.xml") for folder in ("vv_safe","safe_annotations")]
                if annotation_product!=product or int(product.split("_")[-3])!=int(name[4]) or product.split("_")[-2].lower()!=name[5]:
                    raise ValueError("Inconsistent source identifiers")
                same, inst = verify_safe(annotations,name,swath,first_line)
                checks.update({k:int(v) for k,v in same.items()})
                arrays = [np.load(f,allow_pickle=False,mmap_mode="r") for f in (vv,vh)]
                if arrays[0].shape!=arrays[1].shape or arrays[0].dtype!=arrays[1].dtype:
                    raise ValueError("Observed complex array types or dimensions differ")
                stat, usable, paired, blocks, qa = compare(*arrays, seed=[20261202,int(day),swath,j])
                heights.append(len(arrays[0])); scores.append(stat); instruments.append(inst)
                support.append((usable,paired,blocks,qa))
            day_scores.extend(scores)
            instruments[0]["max_focused_burst_sensing_time_difference_s"] = max(i["max_focused_burst_sensing_time_difference_s"] for i in instruments)
            data["swaths"][str(swath)] = dict(eligible_author_chips=total,selected=len(selected),pulse_counts=heights,
                range_columns=512,complex_dtype=str(arrays[0].dtype),matching_fields_chip_counts=checks,
                instrument=instruments[0],common_positive_energy_blocks=sum(r[0] for r in support),
                paired_positive_energy_blocks=sum(r[1] for r in support),all_blocks=sum(r[2] for r in support),
                chips_with_defined_moment=sum(bool(s) for s in scores),
                direct_dft_check_count=sum(r[3] is not None for r in support),
                direct_dft_block_relative_error=summarize([r[3] for r in support if r[3] is not None]),
                probe=summarize_probes(scores))
            report["sampled_chips"]+=len(selected)
        data["chips_with_defined_moment"]=sum(bool(s) for s in day_scores)
        data["probe"]=summarize_probes(day_scores)
        report["dates"][day]=data
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("results.json"))
    args=parser.parse_args()
    main(args.study,args.out)

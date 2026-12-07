"""Survey a fixed wet grid in real 311802 VH packets without vessel positions."""

from argparse import ArgumentParser
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M = runpy.run_path(str(ROOT / "horten_moss_311802_native_main_beam_recheck" / "study.py"))
B = M["BASE"]
P = M["P"]
C = M["C"]
ACCESS = M["NATIVE_ACCESS"]
T = M["TRANSFORM"]
N = 32
CAP = 12 * 1024 * 1024
OFFSETS = np.arange(-6, 7)
DRAW = tuple(B["RANGE_CONTROLS"])
LOCAL = np.arange(-16, 17)
MARGIN = max(abs(x) for x in DRAW) + int(LOCAL.max())
NMS_M = 240


def byte_budget(lookup, starts):
    _, offsets, _, _, _, echo_first = lookup
    return sum(offsets[echo_first + b] - offsets[echo_first + a]
               for a, b in M["union_windows"](starts))


def under_cap(rows, lookup, tail_start):
    bounds = [x.start_pri for x in rows]
    if not bounds:
        raise ValueError("No geometrically eligible wet cells")
    planned = byte_budget(lookup, [*bounds, tail_start])
    if planned <= CAP:
        return rows, planned, None
    midpoint = (min(bounds) + max(bounds) + N - 1) / 2
    choices = sorted({max(abs(x.start_pri-midpoint), abs(x.stop_pri-midpoint)) for x in rows})
    lo, hi = 0, len(choices)
    while lo < hi:
        at = (lo + hi) // 2
        limit = choices[at]
        picked = [x for x in rows if max(abs(x.start_pri-midpoint), abs(x.stop_pri-midpoint)) <= limit]
        if byte_budget(lookup, [x.start_pri for x in picked]+[tail_start]) <= CAP:
            lo = at + 1
        else:
            hi = at
    if not lo:
        raise ValueError("No feasible symmetric subdomain under the exact public byte limit")
    limit = choices[lo-1]
    picked = [x for x in rows if max(abs(x.start_pri-midpoint), abs(x.stop_pri-midpoint)) <= limit]
    return picked, planned, float(limit)


def read_sections(archive, lookup, starts, fixed_tail, source):
    base, offsets, sizes, missing, _, echo_first = lookup
    digest = sha256()
    raw = {}
    unique = M["union_windows"](starts)
    for start, stop in unique:
        a, b = echo_first + start, echo_first + stop
        if any(missing[a:b]):
            raise ValueError("Selected native packets marked lost in their original annotation")
        block = archive.get(base+offsets[a], offsets[b]-offsets[a])
        digest.update(block)
        for idx in range(a, b):
            frame = block[offsets[idx]-offsets[a]:offsets[idx+1]-offsets[a]]
            if frame[12:16] != ACCESS["ISP_SYNC"] or sizes[idx] != 7+int.from_bytes(frame[4:6], "big"):
                raise ValueError("Original measurement packet disagrees with its public annotation")
            raw[idx-echo_first] = frame
    if sha256(b"".join(raw[idx] for idx in range(fixed_tail, fixed_tail+N))).hexdigest() != source["science_sha256"]:
        raise ValueError("Baseline tail window fails its earlier byte verification")
    return raw, {"section_count":len(unique),"unique_packets":len(raw),"sha256":digest.hexdigest(),
                 "science_bytes":sum(map(len, raw.values()))}


def decode(raw, lookup, instrument, columns):
    decode_header = T["headers"].decode_secondary_header
    decode_packets = T["decoder"].decode_batched_fdbaq_packets
    times = lookup[-2]
    values = {}
    indices = sorted(raw)
    reference = None
    dt = None
    n_columns = None
    max_error = 0.0
    known_names = (C.PRI_FIELD_NAME, C.RANK_FIELD_NAME, C.SWST_FIELD_NAME, C.RANGE_DEC_FIELD_NAME,
                   C.NUM_QUADS_FIELD_NAME, C.TX_PULSE_LEN_FIELD_NAME, C.TX_RAMP_RATE_FIELD_NAME,
                   C.TX_PULSE_START_FREQ_FIELD_NAME)
    clocks = {}
    counters = {}
    for j in range(0, len(indices), N):
        group = indices[j:j+N]
        rows = [decode_header(raw[idx][6:68]) for idx in group]
        if any(row[C.SWATH_NUM_FIELD_NAME]!=10 or row[C.ERROR_FLAG_FIELD_NAME]
               or row[C.SIGNAL_TYPE_FIELD_NAME]!=0 or row[C.DATA_TAKE_ID_FIELD_NAME]!=23356000
               or row[C.BAQ_MODE_FIELD_NAME] not in (12,13,14) for row in rows):
            raise ValueError("One of the selected packets is invalid or belongs to a different echo group")
        metadata = tuple(T["invariant"](rows,k) for k in known_names)
        pri, rank, swst, dec, quads, delay_length, slope, start_hz = metadata
        if dt is None:
            dt = metadata
            fs = T["range_dec_to_sample_rate"](dec)
            if (pri, rank, swst) != tuple(instrument[x] for x in ("pri_s","rank","swst_s")):
                raise ValueError("Selected pulse clock differs from the pinned echo")
            n = round(delay_length * fs)
            n_columns = 2*quads - n + 1
            if n != instrument["pulse_width"] or columns[0] < 0 or columns[1] > n_columns:
                raise ValueError("Instrument chirp or supported range differs from the published reference")
            t = np.arange(n)/fs
            reference = np.asarray(np.exp(2j*np.pi*(start_hz*t + .5*slope*t**2))/np.sqrt(n), np.complex64)
        elif metadata != dt:
            raise ValueError("Instrument waveform or timing changed within the predetermined domain")
        tags = [T["GPS_EPOCH"] + timedelta(seconds=row[C.COARSE_TIME_FIELD_NAME]-18+row[C.FINE_TIME_FIELD_NAME])
                for row in rows]
        err = max(abs((t-times[idx]).total_seconds()) for idx,t in zip(group,tags))
        max_error = max(max_error, err)
        if err > 20e-6:
            raise ValueError("Packet and original receiver clocks disagree")
        payloads = [raw[idx][68:] for idx in group]
        iq = np.asarray(decode_packets(payloads,quads),dtype=np.complex64)
        anchor = np.asarray(T["decoder"].decode_single_fdbaq_packet(payloads[0],quads),dtype=np.complex64)
        if iq.shape != (len(group),2*quads) or not np.array_equal(anchor,iq[0]) or not np.isfinite(iq).all():
            raise ValueError("Actual decoded pulse geometry is invalid")
        clipped = iq[:,columns[0]:columns[1]+len(reference)-1]
        compressed = fftconvolve(clipped,reference[None,::-1].conj(),mode="valid",axes=1)
        if compressed.shape[1]!=columns[1]-columns[0] or not np.isfinite(compressed).all():
            raise ValueError("Invalid range-dimension interpolation support")
        for idx,t,data,row in zip(group,tags,compressed,rows):
            values[idx] = data
            clocks[idx] = t
            counters[idx] = row[C.PRI_COUNT_FIELD_NAME]
    for a,b in zip(indices,indices[1:]):
        if counters[b]-counters[a]!=b-a:
            raise ValueError("Selected packets are inconsistent with the independently checked contiguous PRI schedule")
    return values,clocks,{"clock_maximum_error_s":max_error,"raw_spacing_m":C.SPEED_OF_LIGHT_MPS/(2*fs),
                           "compressed_full_columns":n_columns,"stored_clipped_columns":columns[1]-columns[0],
                           "decoded_cross_checks":(len(indices)+N-1)//N}


def columns_for(rows, orbit, times, tail, instrument, origins):
    tx_delay = instrument["rank"]*instrument["pri_s"] + instrument["swst_s"]
    lower, upper = 100_000, -1
    spacing = instrument["sample_spacing_m"]
    high = 20397
    supported = []
    for cell in rows:
        xyz = np.asarray(P["ECEF"].transform(cell.longitude,cell.latitude,0.0))
        points = np.broadcast_to(xyz,(N,3))
        ranges = [P["two_way"](points, np.array([P["tsec"](x) for x in times[start:start+N]]) - tx_delay, orbit)
                  for start in (tail,cell.start_pri)]
        col_min = (min(x.min() for x in ranges)-max(origins.values()))/spacing
        col_max = (max(x.max() for x in ranges)-min(origins.values()))/spacing
        # 2 columns cover quantization changes and complex interpolation neighbors.
        a,b = int(np.floor(col_min))-MARGIN-2,int(np.ceil(col_max))+MARGIN+3
        if a>=0 and b<=high:
            supported.append(cell)
            lower,upper=min(a,lower),max(b,upper)
    return supported,(int(lower),int(upper))


def power_trace(compressed, track, ranges):
    template = track[:,None] + LOCAL[None,:]
    spectrum = [B["remove_geometry_phase"](B["interpolate_track"](compressed,template+delta),
                  ranges,C.TX_WAVELENGTH_M) for delta in (0,*DRAW)]
    power = np.asarray([np.mean(abs(x)**2,axis=1) for x in spectrum])
    center = power.shape[1]//2
    bands = np.lib.stride_tricks.sliding_window_view(power,3,axis=1).mean(axis=2)
    cores = center+OFFSETS-1
    centre = bands[0,cores]
    same_doppler = bands[1:,cores]
    other_doppler = bands[0,np.vstack([cores+item for item in B["DOPPLER_CONTROLS"]])]
    if min(np.min(centre), np.min(same_doppler), np.min(other_doppler))<=0:
        raise ValueError("Comparison evaluated zero measured power")
    strongest = np.maximum(same_doppler.max(axis=0), other_doppler.max(axis=0))
    diff = 10*np.log10(centre/strongest)
    p = int(np.argmax(diff))
    side = float(10*np.log10(centre[p]/np.median(same_doppler[:,p])))
    winner = float(diff[p])
    return winner,side


def track_for(cell,start,orbit,clocks,instrument):
    pri = instrument["pri_s"]
    centre = clocks[start+N//2]
    seconds = P["tsec"](centre)+(np.arange(N)-N//2)*pri
    delay=instrument["rank"]*pri+instrument["swst_s"]
    pos=np.asarray(P["ECEF"].transform(cell.longitude,cell.latitude,0.0))
    return P["two_way"](np.broadcast_to(pos,(N,3)),seconds-delay,orbit)


def suppress(candidates):
    selected=[]
    for row,merit in sorted(candidates,key=lambda item:(-item[1],item[0].grid_id)):
        if all((row.easting_m-old.easting_m)**2+(row.northing_m-old.northing_m)**2>NMS_M**2 for old in selected):
            selected.append(row)
    return selected


def counts(grid, comparator):
    outputs={}
    for origin,arms in comparator.items():
        view={}
        for label,cut in (("six_controls",False),("six_controls_plus_fixed_8db",True)):
            lists={}
            for arm, records in arms.items():
                lists[arm]=[(cell, score[0]) for cell,score in zip(grid,records)
                            if score[0]>0 and (not cut or score[1]>=8.0)]
            final={arm:suppress(items) for arm,items in lists.items()}
            ids={arm:{row.grid_id for row in items} for arm,items in final.items()}
            view[label]={"tail_before_nms":len(lists["tail"]),"main_before_nms":len(lists["main"]),
                         "tail_after_nms":len(final["tail"]),"main_after_nms":len(final["main"]),
                         "matched_exact_grid_id_after_nms":len(ids["tail"] & ids["main"])}
        for arm, records in arms.items():
            view[arm+"_top_control_margin_min_median_max_db"]=P["describe"]([row[0] for row in records])
        outputs[origin]=view
    return outputs


def run(candidate_consumer=None, sample_consumer=None, grid_provider=None):
    B["verify_sign_and_periodicity"]()
    if grid_provider is None:
        geometry=runpy.run_path(str(ROOT/"horten_311802_blind_grid_geometry"/"geometry.py"))
        grid_provider=geometry["apply_to_grid"]
    beam,product,baseline=M["verified_receipts"]()
    instrument=baseline["raw_native"]
    origins=baseline["origin_m"]
    echo=beam["packet_clock"]
    tail=echo["checked_offsets_from_echo_start"][2]
    archive=ACCESS["Archive"](product["url"],cap=CAP+3_000_000)
    lookup=M["annotations_and_offsets"](archive,product,echo,instrument["pri_s"])
    read_metadata=archive.transferred
    orbit,orbit_receipt=P["orbit"](P["ORBIT_NAMES"][0])
    rows=[]
    aggregate=grid_provider(lambda grid,ctx:rows.extend(grid))
    geometric=len(rows)
    rows,columns=columns_for(rows,orbit,lookup[-2],tail,instrument,origins)
    measured_support=len(rows)
    rows,uncapped,limit=under_cap(rows,lookup,tail)
    rows,columns=columns_for(rows,orbit,lookup[-2],tail,instrument,origins)
    expected=byte_budget(lookup,[x.start_pri for x in rows]+[tail])
    if expected>CAP:
        raise ValueError("Exact selected union spills past the registered byte budget")
    receipt_prelock=sha256(json.dumps(sorted((row.grid_id,row.start_pri) for row in rows)).encode()).hexdigest()
    result={"geometry":aggregate,"nominal_eligible_centres":geometric,"full_range_control_centres":measured_support,
            "unique_centres_actually_scored":len(rows),"wet_cell_grid_area_km2":sum(float(x.water_overlap_m2) for x in rows)/1e6,
            "unclipped_full_wet_cell_area_km2":sum(bool(x.is_full_water_cell) for x in rows)*(aggregate["grid_spacing_m"]**2/1e6),
            "proposal_without_budget_science_bytes":uncapped,"symmetric_half_span_pri":limit,
            "pre_science_cell_and_window_plan_sha256":receipt_prelock,"raw_archive_metadata_bytes":read_metadata,
            "bounds_read_guard_columns":MARGIN,"orbit_receipt":orbit_receipt}
    print(json.dumps({"pre_science_fixed_grids":len(rows),"pre_science_bytes":expected,
                      "plan_sha256":receipt_prelock}), flush=True)
    frames,receipt=read_sections(archive,lookup,[x.start_pri for x in rows]+[tail],tail,product)
    native,clocks,decoding=decode(frames,lookup,instrument,columns)
    del frames
    results={origin:{"tail":[],"main":[]} for origin in origins}
    for arm in ("tail","main"):
        for cell in rows:
            start=tail if arm=="tail" else cell.start_pri
            compressed=np.array([native[idx] for idx in range(start,start+N)])
            ranges=track_for(cell,start,orbit,clocks,instrument)
            for name,origin in origins.items():
                trace=(ranges-origin)/decoding["raw_spacing_m"]-columns[0]
                results[name][arm].append(power_trace(compressed,trace,ranges))
                if sample_consumer is not None:
                    sample_consumer(name, arm, cell, compressed, trace, ranges)
    receipt = result | {"science":receipt,"decoding":decoding,"blind_candidates":counts(rows,results),
                     "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                     "input_ferry_or_ais_positions":0,"saved_blind_cell_locations_or_waveforms":0,
                     "formal_independently_scoreable_water_km2":0}
    if candidate_consumer is not None:
        candidate_consumer(receipt, rows, results)
    return receipt


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    args=parser.parse_args()
    result=run()
    body=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    args.output.write_bytes(body)
    print(json.dumps({"sha256":sha256(body).hexdigest(),"blind_candidates":result["blind_candidates"],
                      "science":result["science"],"wet_cell_grid_area_km2":result["wet_cell_grid_area_km2"]}))

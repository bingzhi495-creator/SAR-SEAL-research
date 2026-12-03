"""Check whether announced civilian chart controls enter two public Borneo native RD apertures."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
from shapely.geometry import Point, Polygon


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "borneo_3aed_water_read"))
import probe as source


GROUPS = (28, 31)
GUARD_M = 1000
PULSES = 64
TAIL_POSITION = 2_695_000
NOMINAL_IW2_STEERING_DEG_S = .979863325
NOMINAL_HALF_BEAM_DEG = .115
POINTING_OFFSETS_DEG = (-.05, 0., .05)


def chart():
    with source.Reader() as reader:
        body, receipt = reader.fetch(source.CHART, 570_000,
                                    params={"catid":218,"id":84,"m":0,"task":"download.send"})
    text = source.PdfReader(io.BytesIO(body)).pages[3].extract_text()
    notice = text[text.index("170/2015"):text.index("171/2015")]
    sections = re.findall(r"\b05[^\d\r\n]+(\d+)['’]\.(\d+)N,\s*114[^\d\r\n]+(\d+)['’]\.(\d+)E", notice)
    points = list(dict.fromkeys((114+(int(lo)+int(flo)/10**len(flo))/60,
                                 5+(int(la)+int(fla)/10**len(fla))/60) for la,fla,lo,flo in sections))
    if len(sections) != 10 or len(points) != 5 or "WGS 84" not in notice:
        raise ValueError("Independent fixed civil chart parse failed")
    return np.array(points), receipt


def read_packets(block):
    chars = block.decode("ascii")
    parser = json.JSONDecoder()
    for match in re.finditer(r'\{\s*"packet_version_number"', chars):
        try:
            packet, _ = parser.raw_decode(chars, match.start())
        except json.JSONDecodeError:
            continue
        yield packet


def group_plan(grp, item, points):
    url = source.ECHO.replace("burst_28", f"burst_{grp}")
    with source.Reader() as reader:
        body, head = reader.fetch(url+"zarr.json?instrument_prefix=8192",8192,span=(0,8191))
        first = next(read_packets(body))
        body, tail = reader.fetch(url+f"zarr.json?edge_exact={TAIL_POSITION}",12000,
                                  span=(TAIL_POSITION,TAIL_POSITION+11999))
        terminal = list(read_packets(body))[-1]
        body, meta_rec = reader.fetch(url+"echo/zarr.json",4096)
        meta = json.loads(body)
        body, cat = reader.fetch(source.CMR,10000,params={"concept_id":item["slc_catalog_id"]})
        (burst,) = json.loads(body)["feed"]["entry"]
        p0, pn = source.stamp(first), source.stamp(terminal)
        pri = first["pri"]
        total_pulses, width = meta["shape"]
        pulse_fields = ("rank","pri","swst","range_decimation","samples_per_line","signal_type_name","swath_number")
        time_approx = (total_pulses-1)*pri
        if not (head["object_bytes"] == tail["object_bytes"] and first["rank"] == 8
                and first["range_decimation"] == 11 and abs((pn-p0).total_seconds()-time_approx) <= 20e-6
                and total_pulses == terminal["pri_count"]-first["pri_count"]+1
                and all(first[k] == terminal[k] for k in pulse_fields)
                and first["signal_type_name"]=="echo" and first["swath_number"]==11
                and abs((p0-datetime.fromisoformat(burst["time_start"].replace("Z","+00:00"))).total_seconds()) < .003):
            raise ValueError("First and last physical packet headers disagree with burst size or catalog time")
        footprint=Polygon(np.array(burst["polygons"][0][0].split(),float).reshape(-1,2)[:,::-1])
        nominal=np.array([footprint.covers(Point(*point)) for point in points])
        exact_group_end = (pn-p0).total_seconds()
        samples = np.arange(total_pulses)*pri
        samples[-1] = exact_group_end
        reference = np.arange(-8.,10.001,.01)
        query = np.concatenate((samples,reference))
        orb, vel, orbit_rec = source.orbit(reader,[p0+timedelta(seconds=float(x)) for x in query])
        points_xyz=source.ecef(points)
        relative = points_xyz[:,None,:]-orb[None,:,:]
        ranges=np.linalg.norm(relative,axis=-1)
        radial=np.einsum("ijk,jk->ij",relative,vel)
        if not np.all(np.diff(radial[:,total_pulses:],axis=1)<0):
            raise ValueError("Projected geometric zero-Doppler roots not uniquely bracketed")
        if not (np.all(radial[:,total_pulses:][:,0]>0) and np.all(radial[:,-1]<0)):
            raise ValueError("Extend diagnostic root bracket before claiming a time exclusion")
        root_seconds=np.array([np.interp(0,line[::-1],reference[::-1]) for line in radial[:,total_pulses:]])
        fs=4*37.53472224e6*4/11
        origin,spacing = source.C*(first["rank"]*pri+first["swst"])/2,source.C/(2*fs)
        chirp=round(fs*first["tx_pulse_length"])
        lo=np.floor((ranges[:,:total_pulses].min(axis=1)-GUARD_M-origin)/spacing).astype(int)
        hi=np.ceil((ranges[:,:total_pulses].max(axis=1)+GUARD_M-origin)/spacing).astype(int)+chirp-1
        range_full = (lo>=0)&(hi<width)
        zero_in_time = (radial[:,0]>=0)&(radial[:,total_pulses-1]<=0)
        guard_aperture_s = PULSES/2*pri + 20e-6
        zero_and_64 = (root_seconds>=guard_aperture_s)&(root_seconds<=exact_group_end-guard_aperture_s)
        lo_out = [int(lo[nominal].min()),int(hi[nominal].max())]
        squint=np.rad2deg(np.arcsin(radial[:,:total_pulses]/(ranges[:,:total_pulses]
                                               *np.linalg.norm(vel[:total_pulses],axis=1))))
        # The packet codes anchor time ordering only. The centered linear beam and offsets are assumptions.
        steer = (samples - exact_group_end / 2) * NOMINAL_IW2_STEERING_DEG_S
        nominal_beam = np.stack([np.abs(squint - steer - bias) <= NOMINAL_HALF_BEAM_DEG
                                 for bias in POINTING_OFFSETS_DEG])
        widths = np.pad(nominal_beam.cumsum(axis=2), ((0,0),(0,0),(1,0)))
        eligible = (widths[:,:,PULSES:] - widths[:,:,:-PULSES]) == PULSES
        starts = np.arange(total_pulses - PULSES + 1)
        storage_rows = meta["chunk_grid"]["configuration"]["chunk_shape"][0]
        same_row = (starts >= first["rank"]) & (starts // storage_rows == (starts+PULSES-1) // storage_rows)
        eligible = eligible[:,:,same_row] & (nominal & range_full)[None,:,None]
        in_any = eligible.any(axis=2)
        robust = eligible.all(axis=0)
        sweep = {"rate_deg_per_s_from_historical_aux_IW2":NOMINAL_IW2_STEERING_DEG_S,
                 "assumed_nominal_half_beam_deg":NOMINAL_HALF_BEAM_DEG,
                 "modeled_linear_centered_beam_endpoints_deg":[float(steer[0]),float(steer[-1])],
                 "pointing_offsets_deg":list(POINTING_OFFSETS_DEG),
                 "nominal_site_counts_with_at_least_one_same_storage_row_64_pulse_window":in_any.sum(axis=1).tolist(),
                 "sites_with_same_window_across_all_offsets":int(robust.any(axis=1).sum()),
                 "largest_joint_site_count_same_window_across_all_offsets":int(robust.sum(axis=0).max()),
                 "calibrated_off_zero_doppler_echo_verified":False}
        report = {"group":grp,"slc_burst":burst["title"],"slc_catalog_id":burst["id"],
                  "pulse_utc":[p0.isoformat(),pn.isoformat()], "physical_packet_count_from_counters":total_pulses,
                  "first_pri_count":first["pri_count"],"last_pri_count":terminal["pri_count"],
                  "azimuth_address_endpoints":[first["azimuth_beam_address"],terminal["azimuth_beam_address"]],
                  "pri_s":pri,"fast_time_samples":width,"chunk_shape":meta["chunk_grid"]["configuration"]["chunk_shape"],
                  "chart_controls_in_nominal_slc":int(nominal.sum()),
                  "chart_controls_in_nominal_slc_with_complete_guarded_raw_range":int((nominal&range_full).sum()),
                  "guarded_native_raw_range_envelope_all_in_outline_inclusive":lo_out,
                  "target_range_guard_m":GUARD_M,"full_burst_signed_squint_deg_envelope_all_in_outline":
                      [float(squint[nominal].min()),float(squint[nominal].max())],
                  "projected_zero_doppler_span_s_relative_to_first_pulse":
                      [float(root_seconds[nominal].min()),float(root_seconds[nominal].max())],
                  "nominal_chart_controls_with_zero_doppler_inside_raw_time":int((nominal&zero_in_time).sum()),
                  "with_both_complete_range_and_zero_doppler_inside_raw_time":int((nominal&range_full&zero_in_time).sum()),
                  "with_both_complete_range_and_64_centered_pulses":int((nominal&range_full&zero_and_64).sum()),
                  "uncalibrated_centered_nominal_beam_sensitivity":sweep,
                  "proof":{"head_packet_span":head,"terminal_packet_span":tail,"echo_metadata":meta_rec,
                           "official_cmr":cat,"orbit":orbit_rec},"application_body_bytes":reader.total}
        return report


def run():
    index=json.loads((HERE.parent/"borneo_3aed_fixed_reference"/"receipt.json").read_bytes())["radar"]
    groups={r["raw_group"]:r for r in index["groups_with_charted_points"]}
    points, chart_read = chart()
    with ThreadPoolExecutor(len(GROUPS)) as pool:
        reports=list(pool.map(lambda grp:group_plan(grp,groups[grp],points), GROUPS))
    return {"verified_geometry":reports,"chart":chart_read | {"fixed_charted_structures":len(points)},
            "matched_waveform_bytes":0, "qualified_detector_scored":False,
            "source_application_body_bytes":chart_read["body_bytes"]+sum(r["application_body_bytes"] for r in reports)}


if __name__=="__main__":
    result = run()
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)
    (HERE/"receipt.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")

"""Map two historical civilian public berths to bounded Sentinel-1 IW1 RD."""

from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import numpy as np
import requests
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Polygon
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "celtic_82c1_georeferenced_rd"))
import public_inputs as sources
from measure import C, FS, crossings, evidence, two_way, xyz


EPOCH = sources.datetime(2024, 10, 26, 5, 9, tzinfo=sources.timezone.utc)
GPS_EPOCH = (EPOCH - sources.datetime(1980, 1, 6, tzinfo=sources.timezone.utc)).total_seconds() + 18
ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20241115T070633_V20241025T225942_20241027T005942.EOF"
ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/10/" + ORBIT_FILE + ".zip"
MANIFEST = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7.SAFE"
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/"
       "S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D/")
BASE = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr/")
GROUPS = {14: ("G3275918376-ASF",166167690), 17: ("G3275918119-ASF",125199669)}
AUX = {"AUX_INS": ("S1A_AUX_INS_V20190228T092500_G20211103T111906",
                   "2828035c-792f-4ded-be74-a4caecb63169",222773,"d778165287291801e242ab0f04abd923"),
       "AUX_CAL": ("S1A_AUX_CAL_V20190228T092500_G20240327T102320",
                   "aba4c7b4-72bc-4680-b82e-6735182c2527",626089,"e52f432c4d801879aad0a68cf29fdfb1")}
PULSES = 64
PORT_HEIGHTS = (0.,5.,15.)
RANGE_OFFSETS = np.arange(-96,97)
POINTING = (-.05,0.,.05)


def encode(name, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf-8")
    (HERE/name).write_bytes(data)
    return sha256(data).hexdigest()


def read_range(url, start, stop):
    headers = {"Accept-Encoding":"identity", "Range":f"bytes={start}-{stop-1}"}
    with requests.get(url, params={"measurement_44a7_span":f"{start}-{stop-1}"}, headers=headers,
                      auth=lambda r:r, stream=True, timeout=(7,18)) as r:
        label = r.headers.get("Content-Range")
        if r.status_code != 206 or not re.fullmatch(fr"bytes {start}-{stop-1}/\d+",label or ""):
            raise ValueError(f"Server did not preserve exact packet metadata range: {r.status_code}")
        data = r.raw.read(stop-start+1)
    if len(data) != stop-start:
        raise ValueError("Packet metadata region was truncated")
    return data, dict(url=r.request.url,http=206,bytes=len(data),sha256=sha256(data).hexdigest(),content_range=label)


def historical_hulls():
    asof = "2024-10-26T05:08:55Z"
    origin = "https://api.openstreetmap.org/api/0.6/"
    provenance = []
    polys = {}
    for _,way in GROUPS.values():
        data,h = sources.read(f"{origin}way/{way}/history.json",22_000)
        v = max((x for x in json.loads(data)["elements"] if x["timestamp"]<=asof),key=lambda x:x["version"])
        data, latest = sources.read(f"{origin}way/{way}/full.json",20_000)
        nodes = {x["id"]:x for x in json.loads(data)["elements"] if x["type"]=="node" and x["timestamp"]<=asof}
        reconstruct = sorted(set(v["nodes"])-set(nodes))
        if len(reconstruct)>64:
            raise ValueError("Historical node version lookup exceeds the public query scope")

        def exact_node(n):
            data, proof = sources.read(f"{origin}node/{n}/history.json",10_000)
            position = max((x for x in json.loads(data)["elements"] if x["timestamp"]<=asof),key=lambda x:x["version"])
            if position.get("visible") is False or not {"lon","lat"} <= position.keys():
                raise ValueError("Historical node was not visible")
            return n,position,proof

        with ThreadPoolExecutor(max_workers=4) as pool:
            extra = list(pool.map(exact_node,reconstruct))
        nodes.update({n:x for n,x,_ in extra})
        polygon = Polygon([(nodes[n]["lon"],nodes[n]["lat"]) for n in v["nodes"]])
        if not polygon.is_valid or polygon.area<=0 or v.get("tags",{}).get("historic")!="ship":
            raise ValueError("Wrong or invalid historical ship outline")
        polys[way] = polygon
        provenance.append(dict(way_receipts=[h,latest],node_receipts=[r for _,_,r in extra],
                               unique_historical_vertices=len(set(v["nodes"])),way_version=v["version"],
                               way_version_timestamp=v["timestamp"]))
    return polys,dict(as_of=asof, receipts=provenance,feature_count=len(polys),bytes=sum(
        r["bytes"] for x in provenance for r in x["way_receipts"]+x["node_receipts"]))


def get_production():
    sources.EPOCH = EPOCH
    sources.GPS_AT_EPOCH = GPS_EPOCH
    sources.ORBIT = ORBIT
    sources.ORBIT_FILE = ORBIT_FILE
    manifest, mp = sources.read(GRD+"manifest.safe",30_000)
    lineage = {x.get("role"):x.get("name").rsplit("/",1)[-1] for x in sources.xml_bytes(manifest).findall(".//resource")}
    for key,name in {"Level-0 Product": MANIFEST, **{k:v[0]+".SAFE" for k,v in AUX.items()}}.items():
        if lineage[key] != name:
            raise ValueError(f"Wrong collection lineage for {key}")
    grid_begin,gp1 = read_range(GRD+"annotation/iw-vv.xml",0,58_100)
    grid_end,gp2 = read_range(GRD+"annotation/iw-vv.xml",1_810_000,1_918_450)
    sections = [re.search(rb"<"+key+rb"\b[^>]*>.*?</"+key+rb">",grid_begin+grid_end,flags=re.S).group()
                for key in (b"adsHeader",b"radarFrequency",b"orbitList",b"downlinkInformationList",
                            b"replicaInformationList",b"geolocationGrid")]
    grid = sources.xml_bytes(b"<product>"+b"".join(sections)+b"</product>")
    for key, expected in {"missionId":"S1A","polarisation":"VV","absoluteOrbitNumber":"56269",
                           "missionDataTakeId":str(int("06E3F0",16))}.items():
        if grid.findtext("adsHeader/"+key) != expected:
            raise ValueError("Wrong matching Level-1 annotation")
    orbit, op = sources.orbit()
    archives = dict((k,(root,proof)) for k,root,proof in map(sources.open_aux,AUX.items()))
    ins,cal = [archives[x][0] for x in ("AUX_INS","AUX_CAL")]
    timing, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    sweep, = [x for x in ins.iter("swathParams") if x.findtext("swath")=="IW1"]
    gain, = [x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
             if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VV"]
    gains = np.fromstring(gain.findtext("values"),sep=" ")
    angle_axis = (np.arange(gains.size)-gains.size//2)*float(gain.findtext("azimuthAngleIncrement"))
    bands = [crossings(angle_axis,gains,db) for db in (3,6)]
    ref, = [x.find("referenceReplica") for x in grid.iter("replicaInformation") if x.findtext("swath")=="IW1"]
    dec, = [x.find("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation") for x in grid.iter("downlinkInformation")
            if x.findtext("swath") == "IW1"]
    if not np.isclose(float(dec.text),FS,atol=.01,rtol=0) or ref.findtext("pgSource") != "Extracted":
        raise ValueError("Precise range axis or production chirp source changed")
    supp = float(ins.findtext(".//deltaTSuppr"))
    replica = float(ref.findtext("timeDelay"))
    bias = float(timing.findtext("swstBias"))
    delay = supp-replica-bias
    states = [float(np.linalg.norm(orbit(sources.sec(o.findtext("time"))) -
              [float(o.findtext("position/"+k)) for k in "xyz"])) for o in grid.findall(".//orbitList/orbit")]
    points = np.array([tuple(float(x.findtext(k)) for k in ("longitude","latitude","height")) for x in grid.iter("geolocationGridPoint")])
    grid_times = np.array([sources.sec(x.findtext("azimuthTime")) for x in grid.iter("geolocationGridPoint")])
    grid_ranges = np.array([C/2*float(x.findtext("slantRangeTime")) for x in grid.iter("geolocationGridPoint")])
    geom = xyz(*points.T)
    grid_residual = np.linalg.norm(orbit(grid_times)-geom,axis=1)-grid_ranges
    root_dif = np.array([zero_root(orbit,x,t)-t for x,t in zip(geom,grid_times)])
    if max(states)>25 or max(np.abs(grid_residual))>25 or max(np.abs(root_dif))>.005:
        raise ValueError("Public GRD geolocation and precise orbit fail ground mapping check")
    production = dict(grid=grid, orbit=orbit, rangetime_interp=LinearNDInterpolator(points[:,:2],np.column_stack((grid_times,grid_ranges,points[:,2]))),
        carrier=float(grid.findtext(".//radarFrequency")), sweep=float(sweep.findtext("radarParams/azimuthSteeringRate")),
        bands=bands, delay=delay)
    proof = dict(source_receipts=[mp,gp1,gp2,op]+[q[1] for q in archives.values()], source_lineage=lineage,
                 sampling_frequency_hz=FS, gate_correction_delay_s=delay, correction_slant_m=C*delay/2,
                 delay_components_s={"suppression":supp,"replica":replica,"swst_bias":bias},
                 scan_deg_per_s=production["sweep"], band_angle_degrees=bands,
                 annotation_orbit=lineage.get("AUX_PRE"), state_difference_m=evidence(states),
                 grid_range_difference_m=evidence(grid_residual), grid_zero_time_difference_s=evidence(root_dif))
    return production, proof


def zero_root(orbit,p,t,half=.3):
    return brentq(lambda u:(orbit(u)-p)@orbit(u,1),t-half,t+half,xtol=2e-11)


def packets(data):
    text = data.decode("ascii")
    parser = json.JSONDecoder()
    for item in re.finditer(r'\{\s*"packet_version_number"',text):
        try:
            packet,end = parser.raw_decode(text,item.start())
        except json.JSONDecodeError:
            continue
        yield item.start(),packet


def pkt_time(packet):
    return packet["coarse_time"]-GPS_EPOCH+packet["fine_time"]


def check_asf(concept):
    body, proof = sources.read(sources.CMR,10_000,params={"concept_id":concept,"page_size":1})
    row, = json.loads(body)["feed"]["entry"]
    xml_url, = [x["href"] for x in row["links"] if x.get("href","").endswith(".xml") and
                "_056269_06E3F0_" in x.get("href","")]
    with requests.get(xml_url,auth=lambda req:req,stream=True,timeout=(7,14)) as response:
        access = dict(url=xml_url,http=response.status_code,redirect_hosts=[x.url.split("/")[2] for x in response.history]
                      +[response.url.split("/")[2]])
    footprint = Polygon(np.fromstring(row["polygons"][0][0],sep=" ").reshape(-1,2)[:,::-1])
    if row["id"] != concept or "_IW1_" not in row["title"] or "_VV_" not in row["title"] or not footprint.is_valid:
        raise ValueError("Unexpected ASF burst identity")
    return footprint,sources.sec(row["time_start"]),dict(catalogue=proof,asn_xml=access,id=row["id"],title=row["title"])


def plan(group, source, hull):
    root = BASE+f"burst_{group}/"
    shape, shape_receipt = sources.read(root+"echo/zarr.json",4096)
    meta = json.loads(shape)
    height,width = meta["shape"]
    cy,cx = meta["chunk_grid"]["configuration"]["chunk_shape"]
    body, head = read_range(root+"zarr.json",0,8192)
    packet_list = list(packets(body))
    header = packet_list[0][1]
    start = pkt_time(header)
    pulse = header["pri"]
    chirp = round(FS*header["tx_pulse_length"])
    origin = C/2*(header["rank"]*pulse+header["swst"]+source["delay"])
    spacing = C/2/FS
    footprint, focus_start, focused = check_asf(GROUPS[group][0])
    if (header["swath_number"],header["range_decimation"],header["samples_per_line"]) != (10,8,width) or \
       abs(focus_start-start)>.002 or not footprint.covers(hull) or meta["data_type"]!="complex64" or \
       meta["codecs"][0]["configuration"]["endian"]!="little" or meta["codecs"][1]["name"]!="zstd":
        raise ValueError("Unexpected bound raw and focused support")
    cent = hull.centroid
    v = source["rangetime_interp"](cent.x,cent.y)
    ground = xyz(cent.x,cent.y,0)
    true_zero = zero_root(source["orbit"],ground,float(v[0]),half=2.)
    rr = float(np.linalg.norm(source["orbit"](true_zero)-ground))
    sample_centres = np.arange(height)*pulse
    predicted_time = start+sample_centres
    candidates = np.vstack([ground]+[xyz(*np.asarray(hull.exterior.coords).T,h) for h in PORT_HEIGHTS])
    ranges, angles = two_way(source["orbit"],candidates,predicted_time-header["rank"]*pulse)
    center_scan = (sample_centres-sample_centres[-1]/2)*source["sweep"]
    difference = angles-center_scan
    slant_samples = (ranges-origin)/spacing
    dt = np.arange(height-PULSES+1)
    dt = dt[(dt>=header["rank"]) & (dt//cy == (dt+PULSES-1)//cy)]
    windows = []
    for i in dt:
        j = i+PULSES
        x = slant_samples[:,i:j]
        lo = int(np.floor(x.min()))+RANGE_OFFSETS[0]-2
        hi = int(np.ceil(x.max()))+RANGE_OFFSETS[-1]+chirp+2
        if lo<0 or hi>=width:
            continue
        d = difference[:,i:j]
        admitted = [[bool(np.all((d-shift>=lower)&(d-shift<=upper))) for shift in POINTING]
                    for lower,upper in source["bands"]]
        merit = (sum(admitted[0]),sum(admitted[1]),-float(np.max(np.abs(d))),-(hi//cx-lo//cx),-i)
        windows.append((merit,int(i),list(range(lo//cx,hi//cx+1)),admitted))
    if not windows:
        raise ValueError("No complete 64-pulse range support")
    _,st,columns,admitted = max(windows)
    stride = packet_list[1][0]-packet_list[0][0]
    lo = max(0,st*stride-25_000)
    hi = (st+PULSES)*stride+25_000
    head_data, packet_proof = read_range(root+"zarr.json",lo,hi)
    vals = {q["pri_count"]:q for _,q in packets(head_data)}
    subseq = [vals[header["pri_count"]+j] for j in range(st,st+PULSES)]
    invariants = ("rank","pri","swst","tx_pulse_start_freq","tx_ramp_rate","tx_pulse_length","swath_number",
                  "range_decimation","samples_per_line","instrument_configuration_id")
    if any(not q["sync_marker_valid"] or q["error_flag"] or q["signal_type_name"]!="echo" or q["ssb_flag"] or
           any(q[k]!=header[k] for k in invariants) for q in subseq):
        raise ValueError("Public selected pulse fields failed")
    times = np.asarray([pkt_time(q) for q in subseq])
    if np.max(np.abs(times-predicted_time[st:st+PULSES]))>20e-6 or np.any(np.diff(times)<=0):
        raise ValueError("Unexpected pulse clock against geometry selection")
    exact, squint = two_way(source["orbit"],candidates,times-header["rank"]*pulse)
    relative = squint-(times-start-sample_centres[-1]/2)*source["sweep"]
    admitted_actual = [[bool(np.all((relative-shift>=lower)&(relative-shift<=upper))) for shift in POINTING]
                       for lower,upper in source["bands"]]
    if admitted != admitted_actual:
        raise ValueError("Exact pulse times altered preregistered beam results")
    slots = (exact-origin)/spacing
    local = slots-columns[0]*cx
    if local.min()+RANGE_OFFSETS[0]<1 or local.max()+RANGE_OFFSETS[-1]+chirp+1 >= len(columns)*cx:
        raise ValueError("Actual projected track not supported by selected arrays")
    record = dict(group=group, product=focused, packet_proof=[head,packet_proof],array_proof=shape_receipt,
        declared_shape=[height,width],chunk_shape=[cy,cx], first_centre_clock_from_asf_ms=1000*(start-focus_start),
        row=st//cy, absolute_rows=[st,st+PULSES], chunk_columns=columns,
        acquisition_utc=[sources.iso(times[0]),sources.iso(times[-1])],
        exact_clock_residual_us=float(np.max(np.abs(times-predicted_time[st:st+PULSES]))*1e6),
        zero_doppler_utc=sources.iso(true_zero), zero_doppler_inside_group=bool(start<=true_zero<=predicted_time[-1]),
        grd_grid_interpolated_zero_minus_orbit_s=float(v[0]-true_zero),
        grd_grid_interpolated_slant_minus_orbit_m=float(v[1]-rr), grd_interpolated_height_m=float(v[2]),
        nominal_expected_azimuth_relative_deg_span=[float(relative.min()),float(relative.max())],
        predicted_full_hull_gain=[list(x) for x in admitted_actual], heights_m=list(PORT_HEIGHTS),
        calibrated_range_origin_m=origin, slant_sample_spacing_m=spacing,
        predicted_hull_range_span_m=[float(exact.min()),float(exact.max())],
        predicted_hull_fast_sample_span=[float(slots.min()),float(slots.max())],
        predicted_centroid_mid_folded_doppler_hz=float(((-2*source["carrier"]/C*np.gradient(exact[0],times))[PULSES//2]
                                                       +.5/pulse)%(1/pulse)-.5/pulse),
        first_to_last_beam_address=[subseq[0]["azimuth_beam_address"],subseq[-1]["azimuth_beam_address"]],
        chirp_length=chirp)
    return (record,root,times,header,exact,local)


def score(prepared, carrier):
    rec,root,times,h,exact,local = prepared
    pieces,receipts = [],[]
    cy,cx = rec["chunk_shape"]
    st = rec["absolute_rows"][0]%cy
    for c in rec["chunk_columns"]:
        body,proof = sources.read(root+f"echo/c/{rec['row']}/{c}",400_000,class_="echo")
        raw = zstandard.ZstdDecompressor().decompress(body,max_output_size=cy*cx*8)
        part = np.frombuffer(raw,dtype="<c8").reshape(cy,cx)
        pieces.append(part[st:st+PULSES])
        receipts.append(proof)
    iq = np.hstack(pieces).astype(np.complex128)
    n = rec["chirp_length"]
    t = np.arange(n)/FS
    tx = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(n)
    rc = fftconvolve(iq,tx[None,::-1].conj(),axes=1,mode="valid")
    w = np.hanning(PULSES)
    rd = np.fft.fft(rc*w[:,None],axis=0,norm="ortho")
    if not np.isfinite(rd).all() or not np.any(rd) or not np.isfinite(iq).all():
        raise ValueError("Missing finite native support")
    check = float(abs(np.vdot(tx,iq[17,47:47+n])-rc[17,47])/np.max(abs(rc)))
    fft_check = float(abs(np.dot(rc[:,47]*w,np.exp(-2j*np.pi*21*np.arange(PULSES)/PULSES))/np.sqrt(PULSES)
                          -rd[21,47])/np.max(abs(rd)))
    if max(check,fft_check)>1e-11:
        raise ValueError("Independent direct matched filtering or Fourier check failed")
    phase = (4*np.pi*carrier/C)*(exact[0]-exact[0,0])
    x = local[0,:,None]+RANGE_OFFSETS
    base = np.floor(x).astype(int)
    fraction = x-base
    rows = np.arange(PULSES)[:,None]
    z = rc[rows,base]*(1-fraction)+rc[rows,base+1]*fraction
    shifts = [np.exp(-2j*np.pi*b*np.arange(PULSES)/PULSES) for b in (-8,8)]
    zbar = z*np.exp(1j*phase)[:,None]
    power = np.abs(np.sum(zbar*w[:,None],axis=0)/w.sum())**2
    side = np.abs(RANGE_OFFSETS)>=48
    central = np.abs(RANGE_OFFSETS)<=10
    baseline = np.median(power[side])
    off = [np.abs(np.sum(zbar*shift[:,None]*w[:,None],axis=0)/w.sum())**2 for shift in shifts]
    db = lambda a,b: float(10*np.log10(a/b))
    return dict(group=rec["group"],raw_shape=list(iq.shape),rd_shape=list(rd.shape), nonzero_rd=int(np.count_nonzero(rd)),
        finite_raw=int(np.isfinite(iq).sum()), direct_relative_errors=[check,fft_check], echo_receipts=receipts,
        doppler_spacing_hz=1/h["pri"]/PULSES, center_over_range_flanks_db=db(power[96],baseline),
        local_10_sample_peak_over_range_flanks_db=db(power[central].max(),baseline),
        center_over_minus_plus_8_bin_db=[db(power[96],o[96]) for o in off],
        local_peak_over_minus_plus_8_bin_db=[db(power[central].max(),o[central].max()) for o in off])


def measure_locked(prod, proof, hp, planned):
    lock = dict(production=proof,historical_outline=hp,geometry=[p[0] for p in planned],
                absolute_pointing_offsets_degrees=list(POINTING),phasetrack_bound_to_map_not_peak=True)
    if any(len(p[0]["chunk_columns"])>4 for p in planned):
        raise ValueError("Echo budget permits only four columns per berth")
    lock_sha = encode("LOCK.json",lock)
    contrast = [score(p,prod["carrier"]) for p in planned]
    echoes = sum(r["bytes"] for x in contrast for r in x["echo_receipts"])
    checked = sum(x["bytes"] for x in proof["source_receipts"])+hp["bytes"]+sum(
        sum(r["bytes"] for r in [x[0]["array_proof"],x[0]["product"]["catalogue"]]+x[0]["packet_proof"]) for x in planned)
    encode("receipt.json",dict(lock_sha256=lock_sha, planned_metadata_bytes=checked, signal_bytes=echoes,
        measured=contrast, independent_exact_time_vessel_labels=0, scored=False))


def main():
    hulls, hp = historical_hulls()
    prod, proof = get_production()
    planned = [plan(group,prod,hulls[way]) for group,(_,way) in GROUPS.items()]
    measure_locked(prod,proof,hp,planned)


if __name__ == "__main__":
    main()

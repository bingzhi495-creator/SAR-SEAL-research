"""Bounded, geometry-planned native and focused checks at a same-day civil survey site."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile
import zlib

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from shapely.geometry import Polygon
import tifffile
import zstandard


HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "norway_2bcb_aquaculture_raw_admission" / "probe.py"))
POE = ("https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/"
       "S1A_OPER_AUX_POEORB_OPOD_20210330T143401_V20190609T225942_20190611T005942.EOF")
HREF = "https://cdn.proj.org/no_kv_HREF2018B_NN2000_EUREF89.tif"
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2019/6/10/IW/DV/"
       "S1A_IW_GRDH_1SDV_20190610T052904_20190610T052929_027613_031DC6_DF5A/")
T0 = datetime(2019, 6, 10, 5, 29, tzinfo=timezone.utc)
C = 299792458.0
CARRIER = 5.405e9
N = 64
FREQ_OFFSETS = (-12, -8, 8, 12)
RANGE_OFFSETS = (-80, -40, 40, 80)
INS_URL = "https://sar-mpc.eu/download/b1c50e77-dba1-469f-9cce-2cb6c723fe90/"
INS_ID = "S1A_AUX_INS_V20171017T080000_G20180313T104658"
RAW_ID = "S1A_IW_RAW__0SDV_20190610T052901_20190610T052933_027613_031DC6_2BCB"


def attempt_range(url, start, size):
    end = start + size - 1
    landing = url
    for _ in range(3):
        with requests.get(landing, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                          auth=lambda request: request, timeout=(6, 15), stream=True, allow_redirects=False) as r:
            if r.is_redirect:
                hop = urlsplit(urljoin(landing,r.headers["Location"]))
                assert hop.scheme == "https" and hop.hostname.startswith("cas-bridge.") and hop.hostname.endswith(".hf.co")
                landing = hop.geturl()
                continue
            span = r.headers.get("Content-Range", "")
            assert r.status_code == 206 and span.startswith(f"bytes {start}-{end}/")
            b = r.raw.read(size + 1, decode_content=False)
        assert len(b) == size
        return b, {"url": url, "content_range": span, "bytes": len(b), "sha256": sha256(b).hexdigest()}
    raise RuntimeError("No public exact range after publication CDN redirect")


def exact_range(url, start, size):
    for number in range(3):
        try:
            return attempt_range(url,start,size)
        except requests.RequestException:
            if number==2:
                raise RuntimeError("Three public exact-range requests failed") from None


def sec(t):
    return (datetime.fromisoformat(t.replace("Z", "+00:00")) - T0).total_seconds()


def orbit_data():
    data, receipt = exact_range(POE, 1_080_000, 90_000)
    selected = []
    for b in re.findall(rb"<OSV>.*?</OSV>", data, re.S):
        x = ET.fromstring(b)
        s = sec(x.findtext("UTC")[4:] + "Z")
        if -60 <= s <= 90:
            selected.append((s, [float(x.findtext(k)) for k in "XYZ"],
                             [float(x.findtext("V"+k)) for k in "XYZ"]))
    t, p, v = zip(*selected)
    assert len(t) >= 12 and t[0] < 0 < 35 < t[-1]
    return CubicHermiteSpline(t, p, v, extrapolate=False), receipt


def survey_site():
    payload, context = BASE["read_j"]("https://cmr.earthdata.nasa.gov/search/granules.json", 35000,
                                     params={"concept_id": "G1618034231-ASF"})
    item, = payload["feed"]["entry"]
    coords = np.fromstring(item["polygons"][0][0], sep=" ").reshape(-1, 2)[:, ::-1]
    subset, exact, record = BASE["environmental_control"](Polygon(coords).buffer(0))
    point, = [p for a, p in subset if a["loknr"] == exact]
    assert record["same_day_reference_records"] == 1
    return (point.x, point.y), context, record["survey_catalogue_receipt"]


def site_height(lonlat):
    blob, receipt = BASE["read"](HREF, 280000)
    with tifffile.TiffFile(BytesIO(blob)) as f:
        p = f.pages[0]
        geo = p.geotiff_tags
        assert p.is_tiled and p.shape == (711, 701) and p.tilewidth == p.tilelength == 256
        assert int(p.predictor) == 3 and int(p.compression) == 8 and geo["GTRasterTypeGeoKey"] == 2
        _, _, _, lon0, lat0, _ = geo["ModelTiepoint"]
        dx, dy, _ = geo["ModelPixelScale"]
        qx, qy = (lonlat[0] - lon0) / dx, (lat0 - lonlat[1]) / dy
        ix, iy = int(np.floor(qx)), int(np.floor(qy))
        index = iy//256 * 3 + ix//256
        off, count = p.dataoffsets[index], p.databytecounts[index]
    src = np.frombuffer(zlib.decompress(blob[off:off+count]), dtype=np.uint8).reshape(256, 1024)
    tile = np.ascontiguousarray(np.cumsum(src, axis=1, dtype=np.uint8).reshape(256, 4, 256).swapaxes(1, 2))
    tile = tile.view(">f4").reshape(256, 256)
    a, b = ix % 256, iy % 256
    u, v = qx - ix, qy - iy
    assert a < 255 and b < 255 and np.max(abs(tile[b:b+2,a:a+2])) < 100
    value = (1-v) * ((1-u)*tile[b,a] + u*tile[b,a+1]) + v*((1-u)*tile[b+1,a] + u*tile[b+1,a+1])
    return float(value), receipt


def xyz(lonlat, h):
    lon, lat = np.radians(lonlat)
    ecc = 6.69437999014e-3
    v = 6378137.0 / np.sqrt(1 - ecc * np.sin(lat) ** 2)
    return np.array([(v+h)*np.cos(lat)*np.cos(lon), (v+h)*np.cos(lat)*np.sin(lon),
                     (v*(1-ecc)+h)*np.sin(lat)])


def two_way(orbit, ground, emit):
    first = np.linalg.norm(ground - orbit(emit), axis=-1)
    receive = emit + 2*first/C
    for _ in range(4):
        second = np.linalg.norm(ground - orbit(receive), axis=-1)
        receive = emit + (first + second)/C
    return (first + second) / 2


def production():
    data, manifest_receipt = BASE["read"](GRD+"manifest.safe",40000)
    references = {n.get("role"):n.get("name","").rsplit("/",1)[-1] for n in ET.fromstring(data).iter()
                  if n.tag.split("}")[-1] == "resource" and n.get("role") in ("Level-0 Product","AUX_INS")}
    assert references == {"AUX_INS": INS_ID+".SAFE", "Level-0 Product": RAW_ID+".SAFE"}
    data, annotation_receipt = BASE["read"](GRD+"annotation/iw-vh.xml",1800000)
    grd = ET.fromstring(data)
    with requests.get(INS_URL,auth=lambda r:r,timeout=(6,12),stream=True,allow_redirects=False) as r:
        assert r.status_code==302
        location = urlsplit(r.headers["Location"])
        assert location.scheme=="https" and location.hostname=="obs.eu-nl.otc.t-systems.com"
        assert location.path.endswith("/"+INS_ID+".SAFE.zip")
    with requests.get(location.geturl(),auth=lambda r:r,timeout=(6,12),stream=True,allow_redirects=False) as r:
        assert r.status_code==200
        data = r.raw.read(49001,decode_content=True)
    assert len(data)==47171
    ins_receipt = {"public_source":INS_URL,"status":200,"bytes":len(data),"sha256":sha256(data).hexdigest()}
    assert md5(data).hexdigest() == "c0b1316f4fba301d7e7e0093f4a9edd1"
    with ZipFile(BytesIO(data)) as z:
        member = z.getinfo(INS_ID+".SAFE/data/s1a-aux-ins.xml")
        assert member.file_size < 1500000
        ins = ET.fromstring(z.read(member))
    suppression = float(ins.findtext(".//deltaTSuppr"))
    band_data = {}
    for name in ("IW2","IW3"):
        inst, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath")==name and x.findtext("polarisation")=="VH"]
        beam, = [x for x in ins.iter("swathParams") if x.findtext("swath")==name]
        replica, = [x.find("referenceReplica") for x in grd.findall(".//replicaInformation") if x.findtext("swath")==name]
        assert replica.findtext("chirpSource") == "Nominal"
        bias, delay = float(inst.findtext("swstBias")), float(replica.findtext("timeDelay"))
        band_data[name] = {"nominal_steering_deg_per_s":float(beam.findtext("radarParams/azimuthSteeringRate")),
                           "range_correct_seconds": suppression-delay-bias,
                           "suppression_s": suppression,"replica_s":delay,"SWST_bias_s":bias}
    return grd, band_data, [manifest_receipt,annotation_receipt,ins_receipt]


def group_plan(group, orbit, point, h, band_data):
    prefix = f'{BASE["RFB"]}{BASE["SLUG"]}/burst_{group}/'
    meta, mr = BASE["read_j"](prefix + "echo/zarr.json", 5000)
    b, receipt = BASE["read"](prefix + "zarr.json", 12000, span=12000)
    text = b.decode("ascii")
    first = json.JSONDecoder().raw_decode(text, re.search(r'\{\s*"packet_version_number"', text).start())[0]
    swath = "IW" + str(first["swath_number"]-9)
    length, width = meta["shape"]
    chunk_y, chunk_x = meta["chunk_grid"]["configuration"]["chunk_shape"]
    rank, pri, swst = (first[k] for k in ("rank", "pri", "swst"))
    elapsed = np.arange(length)*pri
    when = (BASE["GPS"] + timedelta(seconds=first["coarse_time"]-18+first["fine_time"]) - T0).total_seconds()
    t = when + elapsed - rank*pri
    pos, vel = orbit(t), orbit(t, 1)
    traj = xyz(point, h) - pos
    squint = np.degrees(np.arcsin(np.sum(traj*vel,axis=1) / (np.linalg.norm(traj,axis=1)*np.linalg.norm(vel,axis=1))))
    nominal_beam = (elapsed - elapsed[-1]/2)*band_data[swath]["nominal_steering_deg_per_s"]
    err = squint-nominal_beam
    centers = np.arange(N//2, length-N//2)
    centers = centers[(centers-N//2)//chunk_y == (centers+N//2-1)//chunk_y]
    chosen = int(centers[np.argmin(abs(err[centers]))])
    aperture = slice(chosen-N//2, chosen+N//2)
    first_headers = list(re.finditer(r'\{\s*"packet_version_number"',text))
    metadata_size = int(receipt["content_range"].rsplit("/",1)[-1])
    stride = float(np.median(np.diff([m.start() for m in first_headers])))
    low = max(0,int(first_headers[0].start()+stride*(aperture.start-65)))
    size = min(410000,metadata_size-low)
    body, selected_header_receipt = exact_range(prefix+"zarr.json",low,size)
    txt = body.decode("ascii")
    words = list(re.finditer(r'\{\s*"packet_version_number"',txt))
    sequence = [json.JSONDecoder().raw_decode(txt,m.start())[0] for m in words[:-1]]
    packets = [w for w in sequence if aperture.start <= w["pri_count"]-first["pri_count"] < aperture.stop]
    assert [w["pri_count"]-first["pri_count"] for w in packets] == list(range(aperture.start,aperture.stop))
    assert all(w["sync_marker_valid"] and not w["error_flag"] and w["signal_type_name"]=="echo"
               and all(w[k]==first[k] for k in ("pri","rank","swst","range_decimation","samples_per_line")) for w in packets)
    pts_utc = [(BASE["GPS"]+timedelta(seconds=w["coarse_time"]-18+w["fine_time"])-T0).total_seconds() for w in packets]
    pulse = np.asarray(pts_utc)-rank*pri
    time_delta = float(np.max(abs(pulse-t[aperture])))
    spacing_delta = float(np.max(abs(np.diff(pulse)-pri)))
    assert time_delta < .002 and spacing_delta < 2e-5, (group,time_delta,spacing_delta)
    fs = 4 * 37.53472224e6 * {8: 3/7, 9: 5/16, 11: 4/11}[first["range_decimation"]]
    n = round(fs * first["tx_pulse_length"])
    step = C / (2*fs)
    origin = C/2*(rank*pri+swst+band_data[swath]["range_correct_seconds"])
    coordinate = {}
    for source_clock, tx in [("rank_PRI", pulse), ("rank_PRI_and_SWST", pulse-swst)]:
        for model_height in (h-5, h, h+5):
            distances = two_way(orbit, xyz(point,model_height),tx)
            d = tx-tx.mean()
            fre = -2*CARRIER/C*(distances@d)/(d@d)
            folded = (fre+0.5/pri)%(1/pri)-0.5/pri
            rbin = (distances-origin)/step
            code = source_clock + ("_nominal_sea" if model_height==h else "_minus5m" if model_height<h else "_plus5m")
            coordinate[code] = {"range": rbin, "freq": float(fre), "folded_freq": float(folded)}
    positions = np.concatenate([m["range"] for m in coordinate.values()])
    left = int(np.floor(positions.min())) - 88
    right = int(np.ceil(positions.max())) + n + 90
    assert 0 <= left < right < width and right-left < 4800
    return {"group": group, "prefix": prefix, "meta": [mr,receipt,selected_header_receipt], "source_parameters":first,
            "chunk_shape": [chunk_y,chunk_x], "aperture":aperture,"fs":fs,"chirp_n":n,
            "positions":coordinate,"sample_spacing_m":step,"shape":meta["shape"],"range_window":[left,right],
            "packet_utc_bound":[(T0+timedelta(seconds=pts_utc[i])).isoformat() for i in (0,-1)],
            "packet_clock_vs_nominal_max_microseconds":time_delta*1e6,
            "packet_spacing_vs_pri_max_microseconds":spacing_delta*1e6,
            "nominal_beam_mismatch_deg":[float(err[aperture].min()),float(err[aperture].max())],
            "raw_chunk_row":(chosen-N//2)//chunk_y,"roi_chunks": list(range(left//chunk_x,(right-1)//chunk_x+1))}


def native_read(plan):
    h,w = plan["chunk_shape"]
    records, arrays = [],[]
    row = plan["raw_chunk_row"]
    pulse = plan["aperture"].start - row*h
    for k in plan["roi_chunks"]:
        b,r = BASE["read"](plan["prefix"]+f"echo/c/{row}/{k}",800000)
        v = zstandard.ZstdDecompressor().decompress(b,max_output_size=h*w*8)
        arrays.append(np.frombuffer(v,dtype="<c8").reshape(h,w)[pulse:pulse+N])
        records.append(r)
    start = plan["roi_chunks"][0]*w
    lo,hi = plan["range_window"]
    raw = np.hstack(arrays)[:,lo-start:hi-start].astype(np.complex128)
    q = plan["source_parameters"]
    t = np.arange(plan["chirp_n"])/plan["fs"]
    chirp = np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    rc = fftconvolve(raw,chirp.conj()[None,::-1],mode="valid",axes=1)
    assert np.allclose(rc[5,33],np.vdot(chirp,raw[5,33:33+len(t)]),rtol=1e-9,atol=1e-8)
    power = abs(np.fft.fftshift(np.fft.fft(rc*np.hanning(N)[:,None],axis=0),axes=0))**2
    summaries = {}
    for model, v in plan["positions"].items():
        k = int(round((v["folded_freq"]*q["pri"]+0.5)*N))%N
        x = int(round(v["range"].mean()-lo))
        periodic = lambda row:(row+np.arange(-1,2))%N
        target = float(np.max(power[periodic(k)][:,x-1:x+2]))
        ctrl = [float(np.max(power[periodic(k+dk)][:,x+dx-1:x+dx+2])) for dx,dk in
                [(r,0) for r in RANGE_OFFSETS]+[(0,f) for f in FREQ_OFFSETS]]
        assert min(ctrl)>0 and target>0
        summaries[model] = {"nominal_slant_sample_nearest": x+lo,"aliased_doppler_hz": v["folded_freq"],
                            "unaliased_doppler_hz": v["freq"],"slowtime_range_migration_samples": float(np.ptp(v["range"])),
                            "site_vs_median_of_eight_controls_db": 10*np.log10(target/np.median(ctrl)),
                            "site_vs_maximum_of_eight_controls_db": 10*np.log10(target/max(ctrl)),
                            "opposite_doppler_sign_site_db_relative_same_control_median":
                                10*np.log10(np.max(power[periodic((-k)%N)][:,x-1:x+2])/np.median(ctrl))}
    return {"group": plan["group"],"native_shape": plan["shape"],"aperture_rows_zero_based": [plan["aperture"].start,plan["aperture"].stop],
            "raw_range_window_zero_based": plan["range_window"],"RD_shape": list(power.shape),
            "selected_packet_UTC_support":plan["packet_utc_bound"],"packet_clock_vs_nominal_max_microseconds":plan["packet_clock_vs_nominal_max_microseconds"],
            "packet_spacing_vs_pri_max_microseconds":plan["packet_spacing_vs_pri_max_microseconds"],
            "range_sample_spacing_m": plan["sample_spacing_m"],"approximate_squint_residual_deg": plan["nominal_beam_mismatch_deg"],
            "models": summaries,"source_header_receipts":plan["meta"],"echo_receipts":records}


def focused_grid(doc, point, height):
    information = doc.find(".//imageInformation")
    start = sec(information.findtext("productFirstLineUtcTime")+"Z")
    stop = sec(information.findtext("productLastLineUtcTime")+"Z")
    rows_dt = float(information.findtext("azimuthTimeInterval"))
    cstep = float(information.findtext("rangePixelSpacing"))
    orbits = doc.findall(".//orbitList/orbit")
    order = [sec(x.findtext("time")+"Z") for x in orbits]
    p = [[float(r.findtext(f"position/{k}")) for k in "xyz"] for r in orbits]
    v = [[float(r.findtext(f"velocity/{k}")) for k in "xyz"] for r in orbits]
    orbit = CubicHermiteSpline(order,p,v,extrapolate=False)
    records = doc.findall(".//coordinateConversionList/coordinateConversion")
    clocks = [sec(c.findtext("azimuthTime")+"Z") for c in records]
    sr0 = [float(c.findtext("sr0")) for c in records]
    gr0 = [float(c.findtext("gr0")) for c in records]
    coefficients = np.stack([np.fromstring(c.findtext("srgrCoefficients"),sep=" ") for c in records])

    def project(loc, h):
        g = xyz(loc,h)
        t = brentq(lambda a: np.dot(orbit(a,1),g-orbit(a)),start-3,stop+3,xtol=1e-10)
        slant = np.linalg.norm(g-orbit(t))
        c = [np.interp(t,clocks,a) for a in coefficients.T]
        sr = slant-np.interp(t,clocks,sr0)
        gr = np.polynomial.polynomial.polyval(sr,c)+np.interp(t,clocks,gr0)
        return np.array([gr/cstep,(t-start)/rows_dt])

    references = doc.findall(".//geolocationGridPoint")
    local = []
    for r in references:
        ll = np.array([float(r.findtext(k)) for k in ("longitude","latitude")])
        distance = np.hypot((ll[0]-point[0])*np.cos(np.deg2rad(point[1])),ll[1]-point[1])*111195
        if distance<45000:
            actual = [int(r.findtext(k)) for k in ("pixel","line")]
            local.append(float(np.linalg.norm(project(ll,float(r.findtext("height")))-actual)*10))
    result = project(point,height)
    return result, {"annotation_geometry_checkpoints_within_45km":len(local),
                    "annotation_pixel_projection_error_m_median_P95_max":np.percentile(local,[50,95,100]).tolist() if local else [],
                    "prediction_method":"Earth-fixed zero-Doppler root plus annotated slant-to-ground polynomial"}


def focused(point, ellipsoid_height, doc):
    url = GRD+"measurement/iw-vh.tiff"
    pfx, hr = exact_range(url,0,131072)
    with tifffile.TiffFile(BytesIO(pfx)) as ds:
        page = ds.pages[0]
        tags = np.asarray(page.tags[33922].value).reshape(-1,6)
        _,width = page.shape
        h,w = page.tilelength,page.tilewidth
        offsets,counts = page.dataoffsets,page.databytecounts
        assert int(page.compression)==8 and int(page.predictor)==1 and page.dtype == np.dtype("uint16")
    ll = np.asarray(point)
    metric = (tags[:,3:5]-ll)*np.array([111195*np.cos(np.radians(ll[1])),111195])
    low = np.isfinite(tags[:,5]) & (abs(tags[:,5])<=25)
    near = np.linalg.norm(metric,axis=1)<40000
    domain = low & near
    result, ref = focused_grid(doc,point,ellipsoid_height)
    result_scope = {"measurement_header_receipt":hr,"matching_raw_name_in_manifest":True,
                    "distinct_low_elevation_local_tiepoints":int(domain.sum()), **ref}
    if ref["annotation_geometry_checkpoints_within_45km"]<5 or ref["annotation_pixel_projection_error_m_median_P95_max"][1]>100:
        return result_scope | {"site_neighborhood_scored":False}
    x,y = (int(round(v)) for v in result)
    row,col = y//h,x//w
    dx,dy = x-col*w,y-row*h
    if min(dx,dy,w-1-dx,h-1-dy)<45:
        return result_scope | {"site_window_spans_more_than_one_GRD_tile":True,"site_neighborhood_scored":False}
    ix = row*((width+w-1)//w)+col
    assert counts[ix]<=1_750_000
    b,tr = exact_range(url,offsets[ix],counts[ix])
    data = np.frombuffer(zlib.decompress(b),dtype="<u2").reshape(h,w)[dy-45:dy+46,dx-45:dx+46].astype(float)**2
    u,v = np.meshgrid(np.arange(-45,46),np.arange(-45,46));rad = u*u+v*v
    rings = [float(np.max(data[rad<=r*r])) for r in (15,30)]
    ref = float(np.median(data[(rad>=30**2)&(rad<=45**2)]))
    return result_scope | {"focused_tile_receipt":tr,"measurement_VH_pixel_size_nominal_m":10,
            "central_150_and_300m_peak_vs_300_to_450m_median_db":[10*np.log10(x/ref) for x in rings],
            "site_neighborhood_scored":True}


def run():
    with ThreadPoolExecutor(max_workers=3) as pool:
        p=pool.submit(survey_site); o=pool.submit(orbit_data); f=pool.submit(production)
        point,known,survey_receipt=p.result(); orbit,orbit_receipt=o.result()
        sea,h_receipt = site_height(point)
        doc,bands,production_receipts = f.result()
        candidates = list(pool.map(lambda g:group_plan(g,orbit,point,sea,bands),(26,27)))
        target = pool.submit(focused,point,sea,doc)
        native = list(pool.map(native_read,candidates))
        image = target.result()
    return {"known_raw_catalogue":known,"independent_survey_catalogue":survey_receipt,"precise_orbit_receipt":orbit_receipt,
            "Kartverket_vertical_correction_receipt":h_receipt,"registered_height_baseline_m":sea,
            "exact_production_receipts":production_receipts,"production_band_settings":bands,
            "public_metadata_only_ground_point_source":"same-day marine aquaculture C survey from 2BCB intake",
            "comparison_scope":"localized measurements at survey point, 6 planned interpretations, no identity or coverage claim",
            "native":native,"focused":image,"formal_score_status":"not_run"}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    args.receipt.write_text(json.dumps(run(),indent=2)+"\n",encoding="utf-8")

"""Read bounded public Sentinel-1 sources for the 82C1 visit, without staging data."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
from shapely.geometry import Polygon
from shapely.ops import unary_union
import zstandard


BASE = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
        "s1a-iw-raw-s-vv-20201203t180616-20201203t180648-035525-04274e.zarr/")
RAW = "S1A_IW_RAW__0SDV_20201203T180616_20201203T180648_035525_04274E_82C1.SAFE"
GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/12/3/IW/DV/"
       "S1A_IW_GRDH_1SDV_20201203T180619_20201203T180644_035525_04274E_6AF9/")
ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20210318T172333_V20201202T225942_20201204T005942.EOF"
ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2020/12/" + ORBIT_FILE + ".zip"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
GROUPS = {25: ("G3012742028-ASF", (7, 8)), 19: ("G3012742006-ASF", (7,))}
AUX = {
    "AUX_INS": ("S1A_AUX_INS_V20171017T080000_G20180313T104658", "b1c50e77-dba1-469f-9cce-2cb6c723fe90", 47171, "c0b1316f4fba301d7e7e0093f4a9edd1"),
    "AUX_CAL": ("S1A_AUX_CAL_V20171017T080000_G20190731T120030", "ec0600cc-9821-45e2-951b-6948df4b6ad0", 626098, "23a81b1cb650db0d444dca8dae43a299"),
    "AUX_PP1": ("S1A_AUX_PP1_V20171017T080000_G20200512T125711", "e278d6af-e294-47a6-94ca-037752cd6d7a", 44055, "7dcce3279459bd269765f722cd658df7"),
}
OCEAN_GIT = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_ocean.geojson"
OCEAN_SHA = "f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2"
EPOCH = datetime(2020, 12, 3, 18, 6, tzinfo=timezone.utc)
GPS_AT_EPOCH = (EPOCH - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds() + 18
PULSES = 64


def read(url, cap, *, prefix=None, params=None, class_="metadata"):
    headers = {"Accept-Encoding": "identity"}
    if prefix is not None:
        headers["Range"] = f"bytes=0-{prefix - 1}"
    for attempt in (1, 2):
        try:
            with requests.Session() as session:
                session.auth = lambda query: query
                with session.get(url, params=params, headers=headers, timeout=(7, 14), stream=True) as response:
                    status = response.status_code
                    length = response.headers.get("Content-Length")
                    interval = response.headers.get("Content-Range")
                    if prefix is None:
                        if status != 200 or (length is not None and int(length) > cap):
                            raise ValueError(f"Public object outside fixed status/byte policy: {url} ({status})")
                    elif status != 206 or interval is None or not interval.startswith(f"bytes 0-{prefix - 1}/"):
                        raise ValueError(f"Unexpected HTTP byte range: {url} ({status})")
                    data = response.raw.read(cap + 1, decode_content=True)
            break
        except (requests.exceptions.RequestException, TimeoutError, OSError):
            if attempt == 2:
                raise RuntimeError(f"Bounded public read failed: {url}") from None
    if len(data) > cap or (prefix is not None and len(data) != prefix):
        raise ValueError(f"Public body does not meet the fixed byte cap: {url}")
    return data, dict(url=url, query=params, data_class=class_, bytes=len(data), http=status,
                      content_range=interval, sha256=sha256(data).hexdigest())


def xml_bytes(data):
    root = ET.fromstring(data)
    for tag in root.iter():
        tag.tag = tag.tag.rsplit("}", 1)[-1]
    return root


def sec(value):
    time = datetime.fromisoformat(value.removeprefix("UTC=").replace("Z", "+00:00"))
    return (time.replace(tzinfo=timezone.utc) - EPOCH).total_seconds()


def iso(seconds):
    return (EPOCH + timedelta(seconds=float(seconds))).isoformat()


def open_aux(item):
    key, (name, uuid, size, expected) = item
    url = "https://sar-mpc.eu/download/" + uuid + "/"
    data, receipt = read(url, size)
    if len(data) != size or md5(data).hexdigest() != expected:
        raise ValueError(f"Archive differs from MPC declaration: {key}")
    with ZipFile(BytesIO(data)) as archive:
        member = archive.getinfo(f"{name}.SAFE/data/s1a-{key.lower().replace('_', '-')}.xml")
        if member.file_size > 7_000_000:
            raise ValueError(f"Auxiliary XML larger than planned: {key}")
        root = xml_bytes(archive.read(member))
    return key, root, receipt | dict(name=name, md5=expected)


def orbit():
    data, receipt = read(ORBIT, 1_200_000)
    with ZipFile(BytesIO(data)) as archive:
        member = archive.getinfo(ORBIT_FILE)
        if member.file_size > 8_000_000:
            raise ValueError("Expected the public precise orbit XML")
        root = xml_bytes(archive.read(member))
    rows = [x for x in root.findall(".//OSV") if abs(sec(x.findtext("UTC"))) <= 160]
    time = np.array([sec(r.findtext("UTC")) for r in rows])
    positions = np.array([[float(r.findtext(k)) for k in ("X", "Y", "Z")] for r in rows])
    speeds = np.array([[float(r.findtext(k)) for k in ("VX", "VY", "VZ")] for r in rows])
    if not (len(time) >= 30 and np.all(np.diff(time) == 10) and time[0] < -100 and time[-1] > 100):
        raise ValueError("Precise POE samples do not cover the pass")
    return CubicHermiteSpline(time, positions, speeds, extrapolate=False), receipt | dict(state_vectors=len(time))


def production():
    manifest, manifest_proof = read(GRD + "manifest.safe", 28000)
    lineage = {x.get("role"): x.get("name").rsplit("/", 1)[-1] for x in xml_bytes(manifest).findall(".//resource")
               if x.get("role") in {*AUX, "Level-0 Product"}}
    if lineage.get("Level-0 Product") != RAW or any(lineage[k] != value[0] + ".SAFE" for k, value in AUX.items()):
        raise ValueError("Unexpected production lineage for the exact measurement")
    with ThreadPoolExecutor(max_workers=5) as pool:
        a = pool.submit(read, GRD + "annotation/iw-vv.xml", 1_900_000)
        p = pool.submit(orbit)
        aids = {k: (r, proof) for k, r, proof in pool.map(open_aux, AUX.items())}
        b, b_proof = a.result()
        poe, p_proof = p.result()
    grd = xml_bytes(b)
    header = grd.find("adsHeader")
    if tuple(header.findtext(key) for key in ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")) != ("S1A", "35525", "272206", "VV"):
        raise ValueError("Wrong GRD annotation")
    cal, = [x for x in aids["AUX_CAL"][0].findall(".//calibrationParams") if x.findtext("swath") == "IW1" and x.findtext("polarisation") == "VV"]
    ins = aids["AUX_INS"][0]
    timing, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath") == "IW1" and x.findtext("polarisation") == "VV"]
    replica, = [x.find("referenceReplica") for x in grd.findall(".//replicaInformation") if x.findtext("swath") == "IW1"]
    if replica.findtext("chirpSource") != "Nominal" or replica.findtext("pgSource") != "Extracted":
        raise ValueError("Unexpected production replica source")
    az = cal.find("azimuthAntennaPattern")
    gain = np.fromstring(az.findtext("values"), sep=" ")
    step = float(az.findtext("azimuthAngleIncrement"))
    angle = (np.arange(len(gain)) - len(gain) // 2) * step
    if not (len(gain) == int(az.find("values").get("count")) and len(gain) % 2 == 1 and np.isfinite(gain).all() and step > 0):
        raise ValueError("Invalid production beam table")
    proof = [manifest_proof, b_proof, p_proof] + [aids[k][1] for k in AUX]
    return dict(grd=grd, orbit=poe, lineage=lineage, suppression=float(ins.findtext(".//deltaTSuppr")),
                bias=float(timing.findtext("swstBias")), replica=float(replica.findtext("timeDelay")),
                cal_angle=angle, cal_gain=gain, carrier=float(grd.findtext(".//radarFrequency")),
                sweep=float(grd.findtext(".//azimuthSteeringRate")),
                exact_txlatch_public=ins.findtext(".//deltaTXLatch") is not None,
                bistatic=sorted({x.text for x in aids["AUX_PP1"][0].findall(".//correctBistaticDelayMethod")}),
                receipts=proof)


def footprint(concept):
    raw, proof = read(CMR, 33000, params={"concept_id": concept, "page_size": 1})
    q, = json.loads(raw)["feed"]["entry"]
    if q["id"] != concept or "_IW1_" not in q["title"] or "_VV_" not in q["title"]:
        raise ValueError("Unexpected focused burst geometry")
    polygons = [Polygon(np.fromstring(s, sep=" ").reshape(-1, 2)[:, ::-1]) for part in q["polygons"] for s in part]
    fixed = json.dumps({k:q[k] for k in ("id","title","time_start","polygons")},sort_keys=True,separators=(",",":"))
    return unary_union(polygons), sec(q["time_start"]), proof | dict(geometry_and_time_sha256=sha256(fixed.encode()).hexdigest())


def packets(data, max_stop):
    text = data.decode("utf8")
    i = text.index("{", text.index("[", text.index('"metadata"')))
    parser = json.JSONDecoder()
    out = []
    for _ in range(max_stop):
        item, i = parser.raw_decode(text, i)
        out.append(item)
        while i < len(text) and (text[i] == "," or text[i].isspace()):
            i += 1
    return out


def read_group(number):
    concept, apertures = GROUPS[number]
    root = BASE + f"burst_{number}/"
    raw, array_proof = read(root + "echo/zarr.json", 4096)
    meta = json.loads(raw)
    height, width = meta["shape"]
    cy, cx = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if meta["data_type"] != "complex64" or meta["zarr_format"] != 3 or cy < PULSES or meta["codecs"][1]["name"] != "zstd":
        raise ValueError("Unsupported public signal array")
    ends = {r: (r * cy + (cy - PULSES) // 2, r * cy + (cy + PULSES) // 2) for r in apertures}
    need = max(s[1] for s in ends.values())
    if need > height:
        raise ValueError("No full row aperture")
    b, header_proof = read(root + "zarr.json?support_prefix=1900000", 1_900_000, prefix=1_900_000)
    all_headers = packets(b, need)
    polygon, cmr_time, footprint_proof = footprint(concept)
    # Combine coarse and fine components relative to the epoch before adding fraction.
    first = all_headers[0]["coarse_time"] - GPS_AT_EPOCH + all_headers[0]["fine_time"]
    if abs(first - cmr_time) > .002:
        raise ValueError("Raw/focused first echo timing failed exact-group binding")
    col_start = (width // cx - 5) // 2
    columns = tuple(range(col_start, col_start + 5))

    def read_chunk(index):
        r, c = index
        body, proof = read(root + f"echo/c/{r}/{c}", 400_000, class_="echo")
        payload = zstandard.ZstdDecompressor().decompress(body, max_output_size=cy * cx * 8)
        if len(payload) != cy * cx * 8:
            raise ValueError("Incomplete raw echo tile")
        return index, np.frombuffer(payload, dtype="<c8").reshape(cy, cx), proof

    with ThreadPoolExecutor(max_workers=6) as pool:
        tiles = list(pool.map(read_chunk, [(r, c) for r in apertures for c in columns]))
    checks = [array_proof, header_proof, footprint_proof] + [x[2] for x in tiles]
    windows = []
    fields = ("range_decimation", "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate", "swst", "pri", "rank", "swath_number", "samples_per_line")
    for r, (start, stop) in ends.items():
        hdr = all_headers[start:stop]
        h = hdr[0]
        count = h["pri_count"]
        if any(any(p[k] != h[k] for k in fields) or p["pri_count"] != count + i or p["signal_type_name"] != "echo" or not p["sync_marker_valid"] or p["error_flag"] for i, p in enumerate(hdr)):
            raise ValueError("Noncontiguous, changing or invalid received echoes")
        if h["range_decimation"] != 8 or h["swath_number"] != 10 or h["samples_per_line"] != width:
            raise ValueError("Unexpected IW1 downlink geometry")
        t = np.array([p["coarse_time"] - GPS_AT_EPOCH + p["fine_time"] for p in hdr])
        if np.max(abs(np.diff(t) - h["pri"])) > 1 / 65536 or np.any(np.diff(t) <= 0):
            raise ValueError("Pulse clock exceeds downlink quantisation")
        iq = np.hstack([tile[start-r*cy:stop-r*cy] for index, tile, _ in tiles if index[0] == r])
        if not np.isfinite(iq).all() or not iq.real.any() or not iq.imag.any():
            raise ValueError("Missing measured complex support")
        beam_codes = [p.get("azimuth_beam_address") for p in hdr]
        windows.append(dict(group=number, row_chunk=r, row_range=(start, stop), columns=columns,
                            first_col=col_start * cx, last_first_mid=first+(height-1)*h["pri"]/2,
                            header=h, time=t, iq=iq, beam_codes=beam_codes))
    return dict(group=number, cmr=concept, raw_start=first, cmr_start=cmr_time, footprint=polygon,
                windows=windows, shape=(height, width), chunk=(cy, cx), receipts=checks)

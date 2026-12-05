"""Measure the fixed April IW2 aperture using the Celtic two-way support estimator."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union
import zstandard

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "celtic_82c1_georeferenced_rd"))
import public_inputs as src
import measure as geo

BASE = (
    "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
    "s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr/burst_33/"
)
RAW = "S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0"
ADJACENT = "S1A_IW_RAW__0SDV_20240403T052459_20240403T052532_053265_0674B9_CC42"
GRD_PREFIX = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/4/3/IW/DV/"
GRD_LABELS = (
    "S1A_IW_GRDH_1SDV_20240403T052438_20240403T052503_053265_0674B9_F83B",
    "S1A_IW_GRDH_1SDV_20240403T052503_20240403T052528_053265_0674B9_B0C5",
)
AUX = {
    "AUX_INS": ("S1A_AUX_INS_V20190228T092500_G20211103T111906", "2828035c-792f-4ded-be74-a4caecb63169", 222773, "d778165287291801e242ab0f04abd923"),
    "AUX_CAL": ("S1A_AUX_CAL_V20190228T092500_G20240327T102320", "aba4c7b4-72bc-4680-b82e-6735182c2527", 626089, "e52f432c4d801879aad0a68cf29fdfb1"),
    "AUX_PP1": ("S1A_AUX_PP1_V20190228T092500_G20220323T153041", "4a6a0ef5-3304-43a7-9ad3-c00a0fec8f1d", 44694, "7954530b1e03a046960813365cbbcf70"),
}
src.EPOCH = datetime(2024, 4, 3, 5, 25, tzinfo=timezone.utc)
src.GPS_AT_EPOCH = (src.EPOCH - datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds() + 18
src.ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20240423T070803_V20240402T225942_20240404T005942.EOF"
src.ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/04/" + src.ORBIT_FILE + ".zip"
CONCEPT = "G2918401293-ASF"
ROW_CHUNK = 7
PULSES = 64


def grd(label):
    address = GRD_PREFIX + label
    manifest, m = src.read(address + "/manifest.safe", 30_000)
    annotation, a = src.read(address + "/annotation/iw-vh.xml", 2_500_000)
    root = src.xml_bytes(annotation)
    header = root.find("adsHeader")
    if tuple(header.findtext(k) for k in ("missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")) != ("S1A", "53265", "423097", "VH"):
        raise ValueError("Unexpected April L1 lineage")
    lineage = {x.get("role"): x.get("name").rsplit("/", 1)[-1] for x in src.xml_bytes(manifest).findall(".//resource")
               if x.get("role") in {*AUX, "Level-0 Product"}}
    for key, value in AUX.items():
        if lineage[key] != value[0] + ".SAFE":
            raise ValueError("Wrong L1 production auxiliary")
    ref, = [x.find("referenceReplica") for x in root.findall(".//replicaInformation") if x.findtext("swath") == "IW2"]
    if (ref.findtext("chirpSource"), ref.findtext("pgSource")) != ("Nominal", "Extracted"):
        raise ValueError("Unexpected reference replica")
    return root, lineage, float(ref.findtext("timeDelay")), [m, a]


def production():
    with ThreadPoolExecutor(max_workers=7) as pool:
        q = [pool.submit(grd, label) for label in GRD_LABELS]
        orbit_future = pool.submit(src.orbit)
        context = {k: (r, p) for k, r, p in pool.map(src.open_aux, AUX.items())}
        first, end = (x.result() for x in q)
        orbit, orbit_receipt = orbit_future.result()
    if first[1]["Level-0 Product"] != RAW + ".SAFE" or end[1]["Level-0 Product"] != ADJACENT + ".SAFE":
        raise ValueError("L1 input slice does not match the April group")
    ins = context["AUX_INS"][0]
    timing, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath") == "IW2" and x.findtext("polarisation") == "VH"]
    swath, = [x for x in ins.iter("swathParams") if x.findtext("swath") == "IW2"]
    cal, = [x for x in context["AUX_CAL"][0].findall(".//calibrationParams") if x.findtext("swath") == "IW2" and x.findtext("polarisation") == "VH"]
    az = cal.find("azimuthAntennaPattern")
    gain = np.fromstring(az.findtext("values"), sep=" ")
    step = float(az.findtext("azimuthAngleIncrement"))
    if len(gain) != int(az.find("values").get("count")) or len(gain) % 2 != 1 or not np.isfinite(gain).all() or step <= 0:
        raise ValueError("Invalid production antenna pattern")
    downlink, = [x for x in first[0].findall(".//downlinkInformation") if x.findtext("swath") == "IW2"]
    reference = downlink.find("downlinkValues")
    geo.FS = float(reference.findtext("rangeDecimation/samplingFrequencyAfterDecimation"))
    return {
        "grd": end[0], "orbit": orbit, "suppression": float(ins.findtext(".//deltaTSuppr")),
        "bias": float(timing.findtext("swstBias")), "replica": first[2], "replica_adjacent": end[2],
        "rank": int(reference.findtext("rank")), "pri": float(reference.findtext("pri")),
        "carrier": float(first[0].findtext(".//radarFrequency")),
        "sweep": float(swath.findtext("radarParams/azimuthSteeringRate")),
        "grd_merged_scalar": float(first[0].findtext(".//azimuthSteeringRate")),
        "cal_angle": (np.arange(len(gain)) - len(gain)//2) * step, "cal_gain": gain,
        "bistatic": sorted({x.text for x in context["AUX_PP1"][0].findall(".//correctBistaticDelayMethod")}),
        "receipts": first[3] + end[3] + [orbit_receipt] + [context[k][1] for k in AUX],
    }


def footprint():
    body, receipt = src.read(src.CMR, 42_000, params={"concept_id": CONCEPT, "page_size": 1})
    item, = json.loads(body)["feed"]["entry"]
    if (item["id"] != CONCEPT or "_IW2_" not in item["title"] or "_VH_" not in item["title"]
            or not any("_053265_0674B9_" in x["href"] for x in item["links"])):
        raise ValueError("Unexpected CMR burst")
    polygons = [Polygon(np.fromstring(s, sep=" ").reshape(-1, 2)[:, ::-1])
                for part in item["polygons"] for s in part]
    fixed = json.dumps({k:item[k] for k in ("id", "title", "time_start", "polygons")}, sort_keys=True)
    return unary_union(polygons), src.sec(item["time_start"]), receipt | {"selected_fields_sha256": sha256(fixed.encode()).hexdigest()}


def group(burst_number=33, expected_metadata=None):
    base = BASE.replace("/burst_33/", f"/burst_{burst_number}/")
    meta, mr = src.read(base + "echo/zarr.json", 4200)
    header_length = 1_550_000
    raw, hr = src.read(base + f"zarr.json?iw2_prefix={header_length}", header_length, prefix=header_length)
    if expected_metadata is not None and (mr["sha256"], hr["sha256"]) != expected_metadata:
        raise ValueError("Waveform metadata differs from the previously verified public packet source")
    arr = json.loads(meta)
    h, w = arr["shape"]
    cy, cx = arr["chunk_grid"]["configuration"]["chunk_shape"]
    if (h, w, cy, cx, arr["data_type"], arr["zarr_format"]) != (1548, 24072, 97, 1505, "complex64", 3):
        raise ValueError("Changed April echo shape")
    start = ROW_CHUNK * cy + (cy-PULSES)//2
    end = start + PULSES
    headers = src.packets(raw, end)
    hdr = headers[start:end]
    q = hdr[0]
    terms = ("range_decimation", "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate",
             "swst", "pri", "rank", "swath_number", "samples_per_line")
    if (q["swath_number"], q["range_decimation"], q["samples_per_line"]) != (11, 11, w):
        raise ValueError("Wrong native IW2 packet fields")
    if any(any(k[name] != q[name] for name in terms) or k["pri_count"] != q["pri_count"]+i
           or not k["sync_marker_valid"] or k["error_flag"] or k["signal_type_name"] != "echo"
           for i, k in enumerate(hdr)):
        raise ValueError("Invalid packet sequence")
    if arr["codecs"][0]["configuration"]["endian"] != "little" or arr["codecs"][1]["name"] != "zstd":
        raise ValueError("Unexpected echo codec")

    def chunk(col):
        body, receipt = src.read(base + f"echo/c/{ROW_CHUNK}/{col}", 540_000, class_="echo")
        iq = zstandard.ZstdDecompressor().decompress(body, max_output_size=cy*cx*8)
        data = np.frombuffer(iq, dtype="<c8").reshape(cy, cx)
        return data[(start-ROW_CHUNK*cy):(end-ROW_CHUNK*cy)], receipt

    cols = tuple(range((w+cx-1)//cx))
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(chunk, cols))
    data = np.hstack([i for i, _ in parts])[:, :w]
    if not np.isfinite(data).all() or not data.real.any() or not data.imag.any():
        raise ValueError("Incomplete measured echo")
    times = np.array([k["coarse_time"] - src.GPS_AT_EPOCH + k["fine_time"] for k in hdr])
    first = headers[0]["coarse_time"] - src.GPS_AT_EPOCH + headers[0]["fine_time"]
    if np.any(np.diff(times) <= 0) or np.max(abs(np.diff(times) - q["pri"])) > 1/65536:
        raise ValueError("Packet times beyond quantisation")
    reg = dict(group=burst_number, row_chunk=ROW_CHUNK, row_range=(start, end), columns=cols, first_col=0,
               last_first_mid=first+(h-1)*q["pri"]/2, header=q, time=times, iq=data,
               beam_codes=[k["azimuth_beam_address"] for k in hdr])
    return reg, first, [mr, hr] + [p for _, p in parts]


def study(ocean_path):
    with ThreadPoolExecutor(max_workers=3) as pool:
        source_future = pool.submit(production)
        group_future = pool.submit(group)
        polygon, official, footprint_receipt = footprint()
        ocean, ocean_receipt = geo.load_ocean(ocean_path, polygon.bounds)
        source = source_future.result()
        native, found, receipts = group_future.result()
    if (abs(official-found) > .002 or native["header"]["rank"] != source["rank"]
            or abs(native["header"]["pri"] - source["pri"]) > 1e-12
            or abs(geo.FS - 4 * 37.53472224e6 * 4 / 11) > 1e-3):
        raise ValueError("Native/official group or clock mismatch")
    annotations = geo.validate_geometry(source)
    window = geo.prepare(native, source)
    limits = {beam: geo.crossings(source["cal_angle"], source["cal_gain"], beam) for beam in (3, 6)}
    boxes = {}
    results = {}
    for scale in geo.SCALES:
        cells = geo.grid(polygon, ocean, scale)
        boxes[scale], results[str(scale)] = geo.support(cells, scale, window, source, limits)
    receipts += source["receipts"] + [footprint_receipt, ocean_receipt]
    output = dict(
        geometry=annotations, selected_group_utc=src.iso(found), cmr_clock_delta_ms=1000*(found-official),
        production=dict(fs=geo.FS, sweep_deg_s=source["sweep"], merged_grd_scalar_deg_s=source["grd_merged_scalar"],
                        source_replica_s=source["replica"], adjacent_replica_s=source["replica_adjacent"],
                        suppression_s=source["suppression"], swst_bias_s=source["bias"],
                        bistatic=source["bistatic"], antenna_db_angle_degrees=limits),
        window=geo.summary(window), support=results, receipts=receipts,
        transfer_bytes=sum(p["bytes"] for p in receipts), wave_bytes=sum(p["bytes"] for p in receipts if p["data_class"]=="echo"),
    )
    return output, boxes, polygon, ocean, window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ocean", type=Path)
    args = parser.parse_args()
    output, *_ = study(args.ocean)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+chr(10),encoding="utf8")
    print(json.dumps({"support":output["support"], "wave_bytes":output["wave_bytes"],
                      "transfer_bytes":output["transfer_bytes"]},indent=2))


if __name__ == "__main__":
    main()

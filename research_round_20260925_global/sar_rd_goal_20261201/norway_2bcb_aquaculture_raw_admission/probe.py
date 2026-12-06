"""Check same-day civil aquaculture survey and native burst bytes of public 2BCB."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests
from scipy.signal import fftconvolve
from shapely.geometry import Point, Polygon
import zstandard


RFB = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
SLUG = "s1a-iw-raw-s-vh-20190610t052901-20190610t052933-027613-031dc6.zarr"
RAW = "S1A_IW_RAW__0SDV_20190610T052901_20190610T052933_027613_031DC6_2BCB"
ENV = "https://gis.fiskeridir.no/server/rest/services/eksterne_tjenester/FiskeridirAPI_akva_feature/FeatureServer"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
GPS = datetime(1980, 1, 6, tzinfo=timezone.utc)
DAY = "2019-06-10"


def read(source, cap, *, params=None, span=None, report=False, hide_query=False):
    url = source
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = f"bytes=0-{span - 1}"
    with requests.Session() as session:
        session.auth = lambda req: req
        for _ in range(3):
            with session.get(url, params=params, headers=headers, timeout=(7, 15), stream=True,
                             allow_redirects=False) as r:
                if r.is_redirect:
                    hop = urlsplit(urljoin(url, r.headers["Location"]))
                    domain = hop.hostname or ""
                    if hop.scheme == "https" and ((domain.startswith("cas-bridge.") and domain.endswith(".hf.co"))
                                                   or (report and domain.endswith(".fiskeridir.no"))):
                        url = hop.geturl()
                        params = None
                        continue
                b = r.raw.read(cap + 1, decode_content=True)
                assert len(b) <= cap and (report or r.status_code == (206 if span else 200))
                if span:
                    assert r.headers["Content-Range"].startswith(f"bytes 0-{span-1}/") and len(b) == span
                name = (ENV if report else source) if hide_query or report or url != source else r.url
                return b, {"public_source": name, "host": urlsplit(r.url).hostname,
                           "status": r.status_code, "bytes": len(b), "sha256": sha256(b).hexdigest(),
                           "content_range": r.headers.get("Content-Range")}
    raise RuntimeError("No delivery after the permitted public mirror redirects")


def read_j(source, cap, **opts):
    b, r = read(source, cap, **opts)
    return json.loads(b), r


def epoch_date(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).date().isoformat()


def exact_native(group):
    branch = f"{RFB}{SLUG}/burst_{group}/"
    z, meta = read_j(branch + "echo/zarr.json", 5000)
    assert z["data_type"] == "complex64" and z["codecs"][-1]["name"] == "zstd"
    b, headers = read(branch + "zarr.json", 96000, span=96000)
    t = b.decode("ascii")
    matches = list(re.finditer(r'\{\s*"packet_version_number"', t))
    packets = [json.JSONDecoder().raw_decode(t, m.start())[0] for m in matches[:16]]
    p = packets[0]
    assert len(packets) == 16 and all(x["pri_count"] == p["pri_count"] + i and x["signal_type_name"] == "echo"
                                       and x["sync_marker_valid"] and not x["error_flag"] for i, x in enumerate(packets))
    sampling = 4 * 37.53472224e6 * {8: 3/7, 9: 5/16, 11: 4/11}[p["range_decimation"]]
    n = round(sampling * p["tx_pulse_length"])
    height, width = z["chunk_grid"]["configuration"]["chunk_shape"]
    assert height >= 16 and z["shape"][1] == p["samples_per_line"]
    k = (z["shape"][1] - width) // (2 * width)
    needed = (n + 511 + width - 1) // width
    arrays, objects = [], []
    for ix in range(k, k + needed):
        body, receipt = read(branch + f"echo/c/0/{ix}", 680000)
        flat = zstandard.ZstdDecompressor().decompress(body, max_output_size=height * width * 8)
        arrays.append(np.frombuffer(flat, dtype="<c8").reshape(height, width)[:16])
        objects.append(receipt)
    full = np.hstack(arrays)[:, :n + 511].astype(np.complex128)
    slow = np.arange(n) / sampling
    chirp = np.exp(2j * np.pi * (p["tx_pulse_start_freq"] * slow + p["tx_ramp_rate"] * slow**2 / 2)) / np.sqrt(n)
    compressed = fftconvolve(full, chirp.conj()[None, ::-1], mode="valid", axes=1)
    rd = np.fft.fftshift(np.fft.fft(compressed * np.hanning(16)[:, None], axis=0, norm="ortho"), axes=0)
    err = float(abs(compressed[5, 151] - np.vdot(chirp, full[5, 151:151+n])) / abs(compressed).max())
    assert err < 2e-12 and np.all(np.isfinite(rd) & (abs(rd) > 0))
    utc = GPS + timedelta(seconds=(p["coarse_time"] - 18 + p["fine_time"]))
    return {"group": group, "swath": "IW" + str(p["swath_number"] - 9), "first_packet_utc": utc.isoformat(),
            "PRI_seconds": p["pri"], "native_echo_shape": z["shape"], "rd_control_shape": list(rd.shape),
            "nonzero_finite_coefficients": int(rd.size), "direct_range_compression_relative_error": err,
            "receipts": [headers, meta, *objects], "RD_window_spatial_association": "burst only; first 16 pulses, central-range control"}


def environmental_control(raw_polygon):
    extent = ",".join(map(str, raw_polygon.bounds))
    params = {"f": "json", "where": "mu_dato >= DATE '2019-05-11' AND mu_dato < DATE '2019-07-11'",
              "geometry": extent, "geometryType": "esriGeometryEnvelope", "spatialRel": "esriSpatialRelIntersects",
              "inSR": 4326, "outSR": 4326, "outFields": "loknr,mu_dato,mu_type,status_lokalitet,plassering,vannmiljo,url"}
    survey, receipt = read_j(ENV + "/7/query", 40000, params=params)
    assert not survey.get("exceededTransferLimit")
    points = [(f["attributes"], Point(f["geometry"]["x"], f["geometry"]["y"])) for f in survey["features"]]
    subset = [(a, p) for a, p in points if raw_polygon.covers(p) and a["vannmiljo"] == "SALTVANN"]
    exact = [(a, p) for a, p in subset if epoch_date(a["mu_dato"]) == DAY]
    ((record, _),) = exact
    assert urlsplit(record["url"]).hostname == "api.fiskeridir.no"
    _, prereport = read(record["url"], 80000, report=True)
    where = "loknr IN (" + ",".join(str(i) for i in sorted({a["loknr"] for a, _ in subset})) + ")"
    j, permit_receipt = read_j(ENV + "/39/query", 40000, params={"f": "json", "where": where,
                               "returnGeometry": "false", "outFields": "loknr,dato_sertifikat,status_lokalitet"}, hide_query=True)
    relevant_dates = [epoch_date(a["dato_sertifikat"]) for f in j["features"] for a in [f["attributes"]]
                      if a["loknr"] == record["loknr"] and a["dato_sertifikat"]]
    return subset, record["loknr"], {
        "survey_catalogue_receipt": receipt, "bounded_envelope_survey_records": len(points),
        "licensed_saltwater_site_count_in_nominal_RAW": len({a["loknr"] for a, _ in subset if a["status_lokalitet"] == "KLARERT"}),
        "survey_date_counts": dict(sorted(Counter(epoch_date(a["mu_dato"]) for a, _ in subset).items())),
        "same_day_reference_records": len(exact), "original_report_receipt_identity_redacted": prereport,
        "current_structure_certification_join_receipt": permit_receipt,
        "same_day_site_later_installation_polygon_certificate_dates": relevant_dates,
    }


def focused_bursts(raw_polygon, points, exact):
    u, receipt = read_j(CMR, 650000, params={"collection_concept_id": "C2709161906-ASF",
                        "temporal": "2019-06-10T05:28:58Z,2019-06-10T05:29:36Z",
                        "bounding_box": ",".join(map(str, raw_polygon.bounds)), "page_size": 120})
    assert u["hits"] == len(u["items"])
    counts = []
    for d in u["items"]:
        a = d["umm"]
        if "_VH_72EE-BURST" not in a["GranuleUR"]:
            continue
        shape = a["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]["Boundary"]["Points"]
        geo = Polygon([(p["Longitude"], p["Latitude"]) for p in shape]).buffer(0)
        inside = {rec["loknr"] for rec, point in points if geo.covers(point)}
        if inside:
            counts.append({"concept_id": d["meta"]["concept-id"], "granule": a["GranuleUR"],
                           "sensing_begin": a["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"],
                           "distinct_dated_survey_sites_inside": len(inside), "same_day_count": int(exact in inside)})
    return counts, receipt


def run():
    raw_refs, raw_cmr = read_j("https://cmr.earthdata.nasa.gov/search/granules.json", 30000,
                               params={"provider": "ASF", "producer_granule_id": RAW})
    product, = [x for x in raw_refs["feed"]["entry"] if x["title"] == RAW + "-RAW"]
    values = [float(x) for x in product["polygons"][0][0].split()]
    geo = Polygon(zip(values[1::2], values[::2])).buffer(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        native = pool.map(exact_native, (26, 27))
        sites, dated, surveys = environmental_control(geo)
        candidate_bursts, catalogue = focused_bursts(geo, sites, dated)
        clocks = []
        for window in native:
            ref, = [row for row in candidate_bursts if row["same_day_count"] and "_" + window["swath"] + "_" in row["granule"]]
            dt = datetime.fromisoformat(window["first_packet_utc"]) - datetime.fromisoformat(ref["sensing_begin"].replace("Z", "+00:00"))
            clocks.append(window | {"ASF_labelled_burst": ref["concept_id"], "first_packet_after_ASF_sensing_begin_microseconds": round(dt.total_seconds()*1e6)})
    assert [v["first_packet_after_ASF_sensing_begin_microseconds"] for v in clocks] == [9, 6]
    return {"raw": RAW, "ESA_raw_science_concept_id": product["id"], "raw_cmr_receipt": raw_cmr,
            "environmental_reference": surveys, "ASF_burst_CMR_receipt": catalogue,
            "focused_bursts_with_licensed_survey_sites": candidate_bursts, "native_waveform_controls": clocks,
            "location_scope": "quantified nominal intersections; no verified fixed-structure radar coordinate or measured object label",
            "score_status": "not_run", "additional_confirmed_scoring_area_km2": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")

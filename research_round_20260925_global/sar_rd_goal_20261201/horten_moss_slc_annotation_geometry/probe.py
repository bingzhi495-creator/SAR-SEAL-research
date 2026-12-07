"""Read public S1D IW1 focused annotations in memory and compare burst metadata."""

from argparse import ArgumentParser
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import md5, sha256
from io import BytesIO
import json
from math import dist
from pathlib import Path
import sys
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "horten_moss_exact_native_focus_access"))
from native import Archive, ROOT, member_start

SUFFIX = {
    "24FB": "S1D_IW_SLC__1SDV_20261206T165321_20261206T165348_005787_00B231_24FB",
    "E59D": "S1D_IW_SLC__1SDV_20261206T165346_20261206T165414_005787_00B231_E59D",
}
TARGET = 311802
RAW_SAMPLE = ("2026-12-06T16:53:47.229271Z", "2026-12-06T16:53:47.247337Z")
NBS = ROOT + "fileServer/nbsArchive/S1D/2026/12/06/IW/"
ASF = "https://cmr.earthdata.nasa.gov/search/concepts/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
CMR_CONCEPTS = {"VH": "G4442601200-ASF", "VV": "G4442601345-ASF"}
ORBIT = "https://s1-orbits.s3.us-west-2.amazonaws.com/"
INSTRUMENT_NAME = "S1D_AUX_INS_V20260319T000000_G20260603T113743"


def utc(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def stamp(time):
    return time.isoformat(timespec="microseconds").replace("+00:00", "Z")


def fields(elem):
    return {node.tag: node.text.strip() for node in elem if node.text and node.text.strip() and len(node) == 0}


def one_named(entries, segment, token, file_suffix):
    return next(entry for entry in entries if Path(entry.filename).parent.name == segment
                and token in Path(entry.filename).name and entry.filename.endswith(file_suffix))


def read_annotations(suffix, polarizations=("VH", "VV")):
    """Return parsed roots and public read receipt. No XML is written to disk."""
    archive = Archive(NBS + SUFFIX[suffix] + ".zip", cap=2_100_000)
    roots = {}
    receipts = {}
    with ZipFile(archive) as source:
        entries = source.infolist()
        manifest, = [entry for entry in entries if Path(entry.filename).name == "manifest.safe"]
        manifest_xml = source.read(manifest)
        manifest_resources = [{"role": node.attrib["role"], "name": node.attrib["name"].split('/')[-1]}
                              for node in ET.fromstring(manifest_xml).findall(".//{*}resource")
                              if node.get("role", "").startswith("AUX_")]
        for pol in polarizations:
            token = f"-iw1-slc-{pol.lower()}-"
            annotation = one_named(entries, "annotation", token, ".xml")
            measurement = one_named(entries, "measurement", token, ".tiff")
            if annotation.compress_type != 0 or measurement.compress_type != 0:
                raise ValueError("NBS SAFE entries are no longer independently byte-addressable")
            body = source.read(annotation)
            root = ET.fromstring(body)
            header = fields(root.find("adsHeader"))
            if (root.tag, header["missionId"], header["swath"], header["polarisation"],
                    int(header["absoluteOrbitNumber"]), int(header["missionDataTakeId"])) != ("product", "S1D", "IW1", pol, 5787, 0xB231):
                raise ValueError("Unexpected embedded XML lineage")
            roots[pol] = root
            receipts[pol] = {"annotation_name": annotation.filename, "annotation_bytes": len(body),
                             "annotation_sha256": sha256(body).hexdigest(), "zip_crc32": f"{annotation.CRC:08x}",
                             "annotation_data_outer_offset": member_start(archive, annotation),
                             "measurement_name": measurement.filename, "measurement_bytes": measurement.file_size,
                             "measurement_data_outer_offset": member_start(archive, measurement)}
    return roots, {"url": archive.url, "archive_size": archive.known_bytes, "entry_count": len(entries),
                   "receipt_by_polarization": receipts, "manifest_bytes": len(manifest_xml),
                   "manifest_sha256": sha256(manifest_xml).hexdigest(), "manifest_auxiliary_resources": manifest_resources,
                   "response_bytes": archive.transferred, "ranges": archive.reads}


def orbit_vectors(root):
    """Return UTC, frame, ECEF position and velocity for each published annotation vector."""
    group = root.find("./generalAnnotation/orbitList")
    vectors = [(utc(item.findtext("time")), item.findtext("frame"),
                tuple(float(item.findtext(f"position/{axis}")) for axis in "xyz"),
                tuple(float(item.findtext(f"velocity/{axis}")) for axis in "xyz")) for item in group.findall("orbit")]
    if len(vectors) != int(group.attrib["count"]) or not vectors:
        raise ValueError("Invalid state-vector list")
    return vectors


def burst_rows(root):
    group = root.find("./swathTiming/burstList")
    rows = group.findall("burst")
    if len(rows) != int(group.attrib["count"]) or not rows:
        raise ValueError("Invalid focused burst list")
    return [(int(node.findtext("burstId")), int(node.find("burstId").attrib["absolute"]), node) for node in rows]


def grid_points(root):
    """Return SLC tie points in memory, with line/pixel, time and slant range fields."""
    group = root.find("./geolocationGrid/geolocationGridPointList")
    rows = [fields(item) for item in group.findall("geolocationGridPoint")]
    if len(rows) != int(group.attrib["count"]) or not rows:
        raise ValueError("Invalid geolocation grid")
    return rows


def selected(root, target=TARGET):
    """Return the focused XML burst, its zero-based index and support arrays."""
    rows = burst_rows(root)
    found = [(index, absolute, node) for index, (identifier, absolute, node) in enumerate(rows) if identifier == target]
    if not found:
        return None
    (index, absolute, node), = found
    timing = root.find("./swathTiming")
    height, width = [int(timing.findtext(name)) for name in ("linesPerBurst", "samplesPerBurst")]
    first = tuple(map(int, node.findtext("firstValidSample").split()))
    last = tuple(map(int, node.findtext("lastValidSample").split()))
    if not len(first) == len(last) == height or any(not (a == b == -1 or 0 <= a <= b < width) for a, b in zip(first, last)):
        raise ValueError("Burst support array differs from declared line/sample counts")
    return {"index": index, "relative_id": target, "absolute_id": absolute, "width": width, "height": height,
            "sensing_first": utc(node.findtext("sensingTime")), "first_zero_doppler": utc(node.findtext("azimuthTime")),
            "azimuth_anx_s": float(node.findtext("azimuthAnxTime")), "tiff_byte_offset": int(node.findtext("byteOffset")),
            "first_valid_sample": first, "last_valid_sample": last}


def observation_catalogue(url, params=None):
    body, metadata = get_public(url, 20_000, params)
    return json.loads(body), metadata


def get_public(url, cap, params=None):
    with requests.get(url, params=params, stream=True, timeout=(7, 18), auth=lambda q: q,
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        body = response.raw.read(cap + 1, decode_content=True)
        if len(body) > cap:
            raise ValueError("Catalogue metadata exceeds the bounded read")
        evidence_url = response.request.url if not response.history else response.history[0].request.url
        resolved = urlsplit(response.url)
        public_origin = urlunsplit((resolved.scheme, resolved.netloc, resolved.path, "", ""))
        return body, {"url": evidence_url, "resolved_public_object_without_query": public_origin, "http": response.status_code,
                      "bytes": len(body), "sha256": sha256(body).hexdigest()}


def exact_instrument(suffix=INSTRUMENT_NAME):
    listing, receipt = observation_catalogue("https://sar-mpc.eu/api/v1/", {"product_name": suffix})
    item, = listing["results"]
    if item["product_name"] != suffix:
        raise ValueError("MPC did not return the manifest's exact auxiliary product")
    archive, meta = get_public(item["remote_url"], 900_000)
    if item["hash"] != "md5:" + md5(archive).hexdigest() or len(archive) != item["size"]:
        raise ValueError("MPC auxiliary archive size or hash failed its listing")
    with ZipFile(BytesIO(archive)) as source:
        member, = [entry for entry in source.infolist() if Path(entry.filename).name == "s1d-aux-ins.xml"]
        if member.file_size > 3_000_000:
            raise ValueError("Auxiliary instrument XML exceeds capped expansion")
        instrument = ET.fromstring(source.read(member))
    iw1 = [{"polarization": elem.findtext("polarisation"), "swst_bias_s": float(elem.findtext("swstBias"))}
           for elem in instrument.findall(".//internalCalibrationParams") if elem.findtext("swath") == "IW1"]
    if len(iw1) != 4 or len({row["swst_bias_s"] for row in iw1}) != 1:
        raise ValueError("Unexpected instrument IW1 calibration entries")
    return {"product": suffix, "mpc_listing": receipt, "archive": meta, "matching_mpc_md5": item["hash"],
            "native_iw1_swst_bias_s": iw1[0]["swst_bias_s"], "matched_iw1_parameter_records": iw1}


def resorb():
    listing, meta = get_public(ORBIT, 25_000, {"list-type": 2, "prefix": "AUX_RESORB/S1D_OPER_AUX_RESORB_OPOD_20261206"})
    tree = ET.fromstring(listing)
    if tree.findtext("{*}IsTruncated") != "false":
        raise ValueError("Orbit prefix listing unexpectedly truncated")
    keys = [node.findtext("{*}Key") for node in tree.findall("{*}Contents")]
    zero = utc(RAW_SAMPLE[0])
    zero_name = zero.strftime("%Y%m%dT%H%M%S")
    qualifying = [key for key in keys if key.rsplit("_V", 1)[1][:-4].split("_")[0] <= zero_name <= key.rsplit("_", 1)[1][:-4]]
    chosen = min(qualifying)
    body, object_read = get_public(ORBIT + chosen, 750_000)
    xml = ET.fromstring(body)
    vectors = [(utc(row.findtext("UTC").removeprefix("UTC=")), "Earth Fixed",
                tuple(float(row.findtext(axis)) for axis in ("X", "Y", "Z")),
                tuple(float(row.findtext(axis)) for axis in ("VX", "VY", "VZ"))) for row in xml.findall(".//OSV")]
    if not (vectors and vectors[0][0] < zero < vectors[-1][0]):
        raise ValueError("Public orbit object does not cover selected native sample")
    return vectors, {"listing": meta, "keys": len(keys), "covering_keys": qualifying,
                     "selected_earliest_created_rapid_orbit": chosen, "object_read": object_read,
                     "vectors": len(vectors), "span_utc": [stamp(vectors[i][0]) for i in (0, -1)]}


def asf_record(pol):
    row, receipt = observation_catalogue(ASF + CMR_CONCEPTS[pol] + ".umm_json")
    attrs = {item["Name"]: item["Values"][0] for item in row["AdditionalAttributes"]}
    link, = [x["URL"] for x in row["RelatedUrls"] if x["URL"].endswith(".tiff")]
    return {"metadata": receipt, "granule": row["GranuleUR"], "attrs": attrs,
            "bounds": row["TemporalExtent"]["RangeDateTime"], "linked_tiff": urlsplit(link).path}


def cdse_records():
    rows, meta = observation_catalogue(CDSE, {"$filter": "BurstId eq 311802 and SwathIdentifier eq 'IW1' "
                                            "and ContentDate/Start ge 2026-12-06T16:53:00Z and ContentDate/Start lt 2026-12-06T16:54:10Z",
                                            "$top": 20})
    if rows.get("@odata.nextLink") or len(rows["value"]) != 2:
        raise ValueError("Unexpected Copernicus burst selection")
    return {row["PolarisationChannels"]: row for row in rows["value"]}, meta


def interpolate_orbit(vectors, time):
    """Cubic Hermite state interpolation inside published ECEF vectors, never extrapolate."""
    i = bisect_left([item[0] for item in vectors], time)
    if i < len(vectors) and vectors[i][0] == time:
        return (*vectors[i][1:], True)
    if not 0 < i < len(vectors):
        return None
    first, frame, p0, v0 = vectors[i - 1]
    last, other_frame, p1, v1 = vectors[i]
    if frame != other_frame:
        raise ValueError("Orbit bracket has inconsistent coordinate frames")
    dt = (last - first).total_seconds()
    s = (time - first).total_seconds() / dt
    p = tuple((2*s**3 - 3*s**2 + 1)*a + (s**3 - 2*s**2 + s)*dt*v + (-2*s**3 + 3*s**2)*b + (s**3 - s**2)*dt*w
              for a, v, b, w in zip(p0, v0, p1, v1))
    velocity = tuple(((6*s**2 - 6*s)*a + (-6*s**2 + 6*s)*b)/dt + (3*s**2 - 4*s + 1)*v + (3*s**2 - 2*s)*w
                     for a, v, b, w in zip(p0, v0, p1, v1))
    return frame, p, velocity, False


def vector_comparison(vectors, attrs):
    checks = {}
    for sample in ("PRE", "POST"):
        pos, vel = [attrs[f"SV_{name}_{sample}"].split(",") for name in ("POSITION", "VELOCITY")]
        if utc(pos[-1]) != utc(vel[-1]):
            raise ValueError("NASA position and velocity have different clocks")
        time = utc(pos[-1])
        state = interpolate_orbit(vectors, time)
        checks[sample.lower()] = {"utc": stamp(time), "covered_by_annotation_orbit_vectors": state is not None}
        near_time, near_frame, near_p, near_v = min(vectors, key=lambda item: abs((item[0] - time).total_seconds()))
        checks[sample.lower()].update(nearest_annotation_knot_utc=stamp(near_time),
                                      nearest_annotation_knot_offset_s=(near_time - time).total_seconds(),
                                      position_norm_difference_at_nearest_annotation_knot_m=dist(near_p, tuple(map(float, pos[:3]))),
                                      velocity_norm_difference_at_nearest_annotation_knot_m_per_s=dist(near_v, tuple(map(float, vel[:3]))))
        if state:
            frame, actual_p, actual_v, exact = state
            checks[sample.lower()].update(frame=frame, exact_xml_vector_at_clock=exact,
                                          position_norm_difference_m=dist(actual_p, tuple(map(float, pos[:3]))),
                                          velocity_norm_difference_m_per_s=dist(actual_v, tuple(map(float, vel[:3]))))
    return checks


def report(root, meta, nasa=None, cop=None):
    header = fields(root.find("adsHeader"))
    burst = selected(root)
    vectors = orbit_vectors(root)
    geo = grid_points(root)
    settings = fields(root.find("./generalAnnotation/productInformation"))
    image = fields(root.find("./imageAnnotation/imageInformation"))
    rank_fields = sorted({node.tag for node in root.iter() if "rank" in node.tag.lower()})
    swath_only = {node.tag: node.text.strip() for node in root.iter() if node.tag in {"swstBias", "referenceReplica"}
                  and node.text and node.text.strip()}
    replicas = [fields(node) for node in root.findall(".//referenceReplica")]
    downlink_fields = [fields(node) for node in root.findall(".//downlinkValues")]
    record = {"archive_read": meta, "header": header, "relative_burst_ids": [row[0] for row in burst_rows(root)],
              "orbit_vectors": len(vectors), "orbit_frame_labels": sorted({item[1] for item in vectors}),
              "orbit_clock_extent": [stamp(vectors[i][0]) for i in (0, -1)],
              "geolocation_points": len(geo), "reported_downlink_rank_fields": rank_fields,
              "reported_swst_bias_or_scalar_replica": swath_only,
              "reference_replica_field_names": sorted({key for row in replicas for key in row}),
              "reference_replica_aggregate": [{key: row.get(key) for key in ("azimuthTime", "chirpSource", "pgSource", "timeDelay")}
                                                for row in replicas],
              "downlink_rank_and_pri": [{key: row.get(key) for key in ("rank", "pri", "swathNumber", "rxChannelId", "eccNumber")}
                                        for row in downlink_fields],
              "downlink_timing_metadata_record_keys": sorted({key for row in root.findall("./generalAnnotation/downlinkInformationList/downlinkInformation") for key in fields(row)}),
              "settings": {key: settings.get(key) for key in ("rangeSamplingRate", "radarFrequency", "azimuthSteeringRate")}}
    if not burst:
        return record | {"selected_burst": None}
    if not nasa or not cop:
        raise ValueError("Matched burst requires both public catalogue controls")
    attrs = nasa["attrs"]
    if not all((burst["absolute_id"] == int(attrs["BURST_ID_ABSOLUTE"]) == int(cop["AbsoluteBurstId"]),
                burst["relative_id"] == int(attrs["BURST_ID_RELATIVE"]) == int(cop["BurstId"]),
                burst["tiff_byte_offset"] == int(attrs["BYTE_OFFSET"]) == int(cop["ByteOffset"]),
                burst["index"] == int(attrs["BURST_INDEX"]),
                burst["first_zero_doppler"] == utc(attrs["AZIMUTH_TIME"]) == utc(cop["AzimuthTime"]),
                abs(burst["azimuth_anx_s"] - float(attrs["AZIMUTH_ANX_TIME"])) < 1e-8,
                burst["sensing_first"] == utc(nasa["bounds"]["BeginningDateTime"]) == utc(cop["ContentDate"]["Start"]),
                int(cop["LinesPerBurst"]) == burst["height"] == int(attrs["LINES_PER_BURST"]),
                int(cop["SamplesPerBurst"]) == burst["width"] == int(attrs["SAMPLES_PER_BURST"]),
                Path(meta["measurement_name"]).name == Path(cop["S3Path"]).name)):
        raise ValueError("Raw metadata/ASF/CDSE burst equivalence checks did not pass")
    step = float(image["azimuthTimeInterval"])
    valid = [(i, a, b) for i, (a, b) in enumerate(zip(burst["first_valid_sample"], burst["last_valid_sample"])) if a >= 0]
    if not valid:
        raise ValueError("Selected burst has no valid focused lines")
    limit = burst["index"] * burst["height"]
    local_ties = [p for p in geo if limit <= int(p["line"]) < limit + burst["height"]]
    fields_only = {key: value for key, value in burst.items() if not key.endswith("valid_sample") and not isinstance(value, datetime)}
    grid_ranges = {key: [min(float(p[key]) for p in local_ties), max(float(p[key]) for p in local_ties)]
                   for key in ("slantRangeTime", "incidenceAngle")}
    raw_start, raw_end = map(utc, RAW_SAMPLE)
    nasa_start, nasa_end = [utc(nasa["bounds"][field]) for field in ("BeginningDateTime", "EndingDateTime")]
    cop_start, cop_end = [utc(cop["ContentDate"][field]) for field in ("Start", "End")]
    return record | {"selected_burst": fields_only | {"sensing_first_utc": stamp(burst["sensing_first"]),
                      "first_zero_doppler_utc": stamp(burst["first_zero_doppler"]), "azimuth_line_interval_s": step,
                      "raster_slant_range_start_s": float(image["slantRangeTime"]),
                      "asf_temporal_bounds": nasa["bounds"], "copernicus_temporal_bounds": cop["ContentDate"],
                      "catalogue_end_difference_s": (nasa_end - cop_end).total_seconds(),
                      "native_VH_sample_completely_within_both_catalogue_bounds": max(nasa_start, cop_start) <= raw_start < raw_end <= min(nasa_end, cop_end),
                      "valid_line_count": len(valid), "valid_line_bounds_zero_based": [valid[0][0], valid[-1][0]],
                      "valid_zero_doppler_clock_bounds": [stamp(burst["first_zero_doppler"] + timedelta(seconds=step * i)) for i in (valid[0][0], valid[-1][0])],
                      "valid_pixel_count": sum(b - a + 1 for _, a, b in valid),
                      "valid_sample_first_bounds": [min(x[1] for x in valid), max(x[1] for x in valid)],
                      "valid_sample_last_bounds": [min(x[2] for x in valid), max(x[2] for x in valid)],
                      "geometry_points_owned_by_burst": len(local_ties), "owned_tie_ranges": grid_ranges,
                      "source_tiff_outer_burst_offset": meta["measurement_data_outer_offset"] + burst["tiff_byte_offset"],
                      "bounding_orbit_agreement": vector_comparison(vectors, attrs)}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "receipt.json")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=7) as pool:
        archives = {key: pool.submit(read_annotations, key) for key in SUFFIX}
        nasa_jobs = {pol: pool.submit(asf_record, pol) for pol in CMR_CONCEPTS}
        cop = pool.submit(cdse_records)
        rapid = pool.submit(resorb)
        instrument = pool.submit(exact_instrument)
    nasa = {pol: job.result() for pol, job in nasa_jobs.items()}
    cop_rows, cop_meta = cop.result()
    result = {}
    rapid_vectors, rapid_meta = rapid.result()
    ins = instrument.result()
    for key, job in archives.items():
        roots, archive = job.result()
        if {row["name"] for row in archive["manifest_auxiliary_resources"] if row["role"] == "AUX_INS"} != {ins["product"] + ".SAFE"}:
            raise ValueError("Published instrument auxiliary does not equal the one cited in the SAFE manifest")
        read_results = {pol: report(root, archive["receipt_by_polarization"][pol], nasa[pol], cop_rows[pol]) for pol, root in roots.items()}
        result[key] = {"archive": archive, "annotation_aggregate": read_results}
        if key == "24FB":
            xml_state = orbit_vectors(roots["VH"])
            comparisons = []
            for time in map(utc, RAW_SAMPLE):
                _, xml_p, xml_v, _ = interpolate_orbit(xml_state, time)
                _, res_p, res_v, _ = interpolate_orbit(rapid_vectors, time)
                comparisons.append({"time_utc": stamp(time), "position_difference_m": dist(xml_p, res_p),
                                    "velocity_difference_m_per_s": dist(xml_v, res_v)})
            rapid_meta["comparison_to_SLC_manifest_predicted_orbit"] = comparisons
    output = {"target_relative_burst": TARGET, "raw_native_VH_sample": RAW_SAMPLE, "archives": result,
              "asf": {pol: {key: row[key] for key in ("metadata", "granule", "linked_tiff")} for pol, row in nasa.items()},
              "copernicus_catalogue": cop_meta, "exact_instrument_auxiliary": ins, "reachable_independent_RESORB": rapid_meta,
              "scientific_raster_payload_bytes": 0, "formal_scored_water_km2": 0}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Check public Sentinel-1 decoder archives with sparse ranges; retain aggregates only."""
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acquire_positive import PublicSession


BASE = "https://sar-mpc.eu/files/"
PACKAGES = {
    "A2020": ("S1A_RAW_Decoding_sample_20200608.zip", "S1A_IW_RAW__0SDV_20200608T101309_20200608T101341_032924_03D05A_A50C"),
    "B2020": ("S1B_RAW_Decoding_sample_20200615.zip", "S1B_S3_RAW__0SDV_20200615T162409_20200615T162435_022046_029D76_F3E6"),
}
NEW = {
    "A2026": "S1A_S5_RAW__0SDV_20260311T185315_20260311T185345_063583_07FDB9_D98B",
    "C2026": "S1C_IW_RAW__0SDV_20260312T044558_20260312T044631_006726_00D957_D0EB",
}
WIKI = "https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip"
PUBLISHED_URL = WIKI + "?inst-v=b25a68c2-6428-45aa-b041-a9f2e4456245"
LIBRARY_URL = ("https://sentiwiki.copernicus.eu/__attachments/"
               "a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/"
               "DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip")
CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
MARINE = "https://www.ncei.noaa.gov/access/services/data/v1"
SOCAT = "https://data.pmel.noaa.gov/socat/erddap/tabledap/socat_v2025_fulldata.csv"


def partial(session, url, bounds):
    with session.get(url, headers={"Range": "bytes=" + bounds, "Accept-Encoding": "identity"},
                     stream=True, timeout=(12, 35)) as response:
        response.raise_for_status()
        extent = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not extent:
            raise ValueError(f"Unverified range {bounds}")
        lo, hi, total = map(int, extent.groups())
        left, right = bounds.split("-")
        expected = (int(left), int(right)) if left else (total - int(right), total - 1)
        if (lo, hi) != expected or hi - lo + 1 > 65536:
            raise ValueError(f"Incorrect or excessive range {bounds}, server sent {extent.group(0)}")
        data = response.raw.read(hi - lo + 1)
        if len(data) != hi - lo + 1:
            raise IOError("Truncated response")
        return data, lo, total


def payload(session, url, at):
    # Original archives use short file names. The first 30 bytes give variable-length fields.
    header = partial(session, url, f"{at}-{at + 29}")[0]
    if not header.startswith(b"PK\x03\x04"):
        raise ValueError("Local file header missing")
    name, extra = struct.unpack_from("<HH", header, 26)
    return at + 30 + name + extra


def archive(item):
    key, (file, scene) = item
    with PublicSession() as session:
        url = BASE + file
        data, outer_tail, total = partial(session, url, "-65536")
        with zipfile.ZipFile(io.BytesIO(data)) as outer:
            raw, = [m for m in outer.infolist() if m.filename.rstrip("/").endswith(scene + ".zip")]
            outer_entries = len(outer.infolist())
        if raw.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Nested raw archive requires other extraction strategy")
        raw_start = payload(session, url, outer_tail + raw.header_offset)
        end = raw_start + raw.file_size - 1
        data, inner_tail, _ = partial(session, url, f"{end - 16383}-{end}")
        with zipfile.ZipFile(io.BytesIO(data)) as inner:
            files = [m for m in inner.infolist() if not m.is_dir()]
        manifests = [m.filename for m in files if m.filename.endswith("/manifest.safe")]
        if len(manifests) != 1 or scene + ".SAFE/" not in manifests[0]:
            raise ValueError("Unexpected SAFE name")
        measurements = [m for m in files if m.filename.endswith(".dat") and not m.filename.endswith(("-annot.dat", "-index.dat"))]
        pols = {}
        for m in measurements:
            polarization = re.search(r"-(vh|vv|hh|hv)-", m.filename).group(1).upper()
            header_at = payload(session, url, inner_tail + m.header_offset)
            prefix, _, _ = partial(session, url, f"{header_at}-{header_at + 1023}")
            if m.compress_type == zipfile.ZIP_DEFLATED:
                prefix = zlib.decompressobj(-15).decompress(prefix, 32)
            elif m.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Unsupported inner compression")
            if prefix[12:16] != bytes.fromhex("352ef853"):
                raise ValueError("Sentinel-1 packet sync marker missing")
            pols[polarization] = {"raw_member_uncompressed_bytes": m.file_size, "packet_sync_valid": True}
        if set(pols) != {"VV", "VH"} or len(measurements) != 2:
            raise ValueError("Expected two distinct raw polarizations")
        return key, dict(url=url, archive_http=206, outer_bytes=total,
                         outer_members=outer_entries, nested_raw_zip_bytes=raw.file_size, safe_product=scene,
                         manifest_present=True, nested_nondirectory_members=len(files), raw_packets=pols,
                         verified_range_bytes=65536 + 30 + 16384 + len(measurements) * (30 + 1024))


def status(session, url):
    with session.get(url, headers={"Range": "bytes=0-15"}, stream=True, timeout=(12, 30)) as response:
        result = {"http": [r.status_code for r in [*response.history, response]],
                  "content_type": response.headers.get("Content-Type")}
        if response.status_code == 206 and re.fullmatch(r"bytes 0-15/\d+", response.headers.get("Content-Range", "")):
            result["valid_zip_header"] = response.raw.read(16).startswith(b"PK\x03\x04")
        return result


def library_archive(session):
    # The current SentiWiki host ignores Range. Cap reads on a 200 response.
    with session.get(LIBRARY_URL, headers={"Range": "bytes=0-16383", "Accept-Encoding": "identity"},
                     timeout=30, stream=True) as response:
        response.raise_for_status()
        prefix = response.raw.read(16384)
        http = response.status_code
    data = prefix
    decoded = NEW["A2026"] + "_Decoded"
    archive_size = None
    has_product_descriptor = False
    for _ in range(6):
        if len(data) < 30 or not data.startswith(b"PK\x03\x04"):
            break
        size = struct.unpack_from("<I", data, 18)[0]
        n, x = struct.unpack_from("<HH", data, 26)
        name = data[30:30+n].decode()
        content = data[30+n+x:]
        if name.endswith("/" + decoded + ".zip"):
            archive_size = size
            data = content  # Enter the stored decoded package; no large read.
        else:
            if name == decoded + "/aresys_product":
                has_product_descriptor = b"<AresysProduct" in zlib.decompressobj(-15).decompress(content[:size], 256)
            data = content[size:]
    if not archive_size or not has_product_descriptor:
        raise ValueError("Combined package no longer starts with the documented decoded product")
    with session.get(LIBRARY_URL, headers={"Range": "bytes=-65536", "Accept-Encoding": "identity"},
                     timeout=30, stream=True) as response:
        response.raise_for_status()
        range_honored = response.status_code == 206 and bool(response.headers.get("Content-Range"))
        at_zero = response.raw.read(30) == prefix[:30]
        return dict(http_prefix=http, prefix_bytes=len(prefix), nested_decoded_zip_bytes=archive_size,
                    prefix_validates_product=NEW["A2026"], aresys_descriptor_valid=True,
                    suffix_http=response.status_code, suffix_honored=range_honored,
                    suffix_returned_same_local_header=at_zero, unprocessed_raw_packets_verified=False)


def catalog(item):
    key, scene = item
    with PublicSession() as session:
        response = session.get(CATALOGUE, params={"$filter": f"Name eq '{scene}.SAFE'",
            "$select": "Id,Name,GeoFootprint,ContentDate,Online"}, timeout=30)
        response.raise_for_status()
        row, = response.json()["value"]
        bounds = shape(row["GeoFootprint"]).bounds
        result = dict(product=scene, cdse_http=response.status_code, cdse_id=row["Id"],
                      utc=row["ContentDate"], footprint_lonlat_bounds=[round(x, 5) for x in bounds])
        cmr = session.get(CMR, params={"short_name": f"SENTINEL-1{scene[2]}_RAW",
                          "readable_granule_name": scene + "-RAW", "page_size": 10}, timeout=30)
        cmr.raise_for_status()
        entries = cmr.json()["feed"]["entry"]
        result["cmr_http"] = cmr.status_code
        result["cmr_ids"] = [r["id"] for r in entries if r["title"] == scene + "-RAW"]
        if key in NEW:
            result["cdse_product_download"] = status(session, f"https://download.dataspace.copernicus.eu/odata/v1/Products({row['Id']})/$value")
        return key, result


def reference(session, date, bbox):
    q = dict(dataset="global-marine", startDate=date, endDate=date, boundingBox=bbox,
             format="json", includeStationLocation="true")
    r = session.get(MARINE, params=q, timeout=35)
    r.raise_for_status()
    records = r.json()
    north, west, south, east = map(float, bbox.split(","))
    if not isinstance(records, list) or any(row["DATE"][:10] != date or
            not south <= float(row["LATITUDE"]) <= north or not west <= float(row["LONGITUDE"]) <= east for row in records):
        raise ValueError("Unexpected day or coordinates in control results")
    return dict(url=r.url, http=r.status_code, records=len(records))


def main():
    ids = {**{k: v[1] for k, v in PACKAGES.items()}, **NEW}
    with ThreadPoolExecutor(2) as pool:
        archives = dict(pool.map(archive, PACKAGES.items()))
        catalogue = dict(pool.map(catalog, ids.items()))
    with PublicSession() as session:
        sources = {}
        for key, date, bbox, regional in [
                ("B2020", "2020-06-15", "-45.88,37.05,-47.58,38.80", "-40,32,-52,48"),
                ("A2026", "2026-03-11", "-15.06,-6.31,-17.02,-5.11", "-10,-12,-22,2")]:
            sources[key] = {"same_day_footprint_enclosure": reference(session, date, bbox),
                            "same_day_regional_control": reference(session, date, regional)}
        query = ("?time&time>=2020-06-15T00:00:00Z&time<=2020-06-15T23:59:59Z"
                 "&latitude>=-47.58&latitude<=-45.88&longitude>=37.05&longitude<=38.80")
        r = session.get(SOCAT + query, timeout=35)
        empty = r.status_code == 404 and "nRows = 0" in r.text
        if not empty and r.status_code != 200:
            r.raise_for_status()
        sources["B2020"]["socat_same_day"] = {"url": r.url, "http": r.status_code,
            "records": 0 if empty else len(r.text.splitlines()) - 2, "server_confirms_zero_rows": empty}
        zen = session.get("https://zenodo.org/api/records/7415948", timeout=30)
        zen.raise_for_status()
        repo = zen.json()
        sources["B2020"]["statsat_june_ais"] = dict(url=zen.url, http=zen.status_code,
            record_access=repo["metadata"]["access_right"], public_files=len(repo.get("files", [])))
        new_link = {u: status(session, u) for u in (PUBLISHED_URL, WIKI)}
        new_link[LIBRARY_URL] = library_archive(session)
        sources["A2026"]["port_control"] = dict(
            url="https://www.sainthelena.gov.sh/arrival-of-mv-karoline-20/",
            evidence="dated weather-dependent scheduled call; no confirmed position at overpass",
            exact_time_ship_label=False)
    out = dict(scope="ESA decoder samples; marine reference counts, no retained target positions",
               archives=archives, catalogue=catalogue, newer_combined_sample=new_link, marine_references=sources,
               new_independent_labelled_passes_admitted=0)
    Path(__file__).with_name("observed.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

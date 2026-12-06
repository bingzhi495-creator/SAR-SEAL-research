"""Check an independent public Sentinel-1 GRD inventory for native echo access."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re

import requests

HERE = Path(__file__).resolve().parent
PROVIDER = "https://huggingface.co/api/datasets/mshaya/sar-ship-gulf"
REVISION = "820ae84a00677d535c4db315adffb129b0d4a835"
RF_L0 = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
NOAA = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais2024"
STANDARD = re.compile(r"S1A_IW_GRDH_1SDV_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([A-F0-9]{6})_[A-F0-9]{4}")
ECHO = re.compile(r"s1([a-d])-iw-raw-s-[vh]{2}-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([a-f0-9]{6})\.zarr")
MAX_LIST_BYTES = 1_400_000


def bounded(url, params=None, *, allow_redirects=False, prefix=None):
    with requests.Session() as session:
        session.auth = lambda request: request
        headers = {"Accept-Encoding": "identity"}
        if prefix is not None:
            headers["Range"] = f"bytes=0-{prefix - 1}"
        with session.get(url, params=params, headers=headers, timeout=(7, 22), stream=True,
                         allow_redirects=allow_redirects) as response:
            limit = prefix if prefix is not None else MAX_LIST_BYTES + 1
            body = response.raw.read(limit, decode_content=True) if response.ok else b""
            if prefix is None and (response.status_code != 200 or len(body) > MAX_LIST_BYTES):
                raise ValueError(f"Bounded public catalogue read failed: {response.status_code} {url}")
            got = dict(status=response.status_code, bytes=len(body),
                       route=[p.status_code for p in response.history] + [response.status_code],
                       final_host=requests.utils.urlparse(response.url).hostname,
                       range=response.headers.get("Content-Range"), next_page=bool(response.headers.get("Link")))
            return body, got


def instant(s):
    return datetime.strptime(s.upper(), "%Y%m%dT%H%M%S")


def iso(s):
    return s.isoformat() + "Z"


def asf_pair(name):
    start, end, orbit, take = STANDARD.fullmatch(name).groups()
    ti, tf = instant(start), instant(end)
    products, _ = bounded(ASF, dict(platform="Sentinel-1A", beamMode="IW", processingLevel="RAW",
                 absoluteOrbit=int(orbit), start=iso(ti - timedelta(minutes=2)),
                 end=iso(tf + timedelta(minutes=2)), output="geojson"))
    valid = []
    for entry in json.loads(products)["features"]:
        p = entry["properties"]
        fid = p["fileID"]
        if f"_{take}_" not in fid or "_IW_RAW__0SDV_" not in fid:
            continue
        x, y = (datetime.fromisoformat(p[key].replace("Z", "+00:00")).replace(tzinfo=None)
                for key in ("startTime", "stopTime"))
        duration = (min(y, tf) - max(x, ti)).total_seconds()
        if duration > 0:
            valid.append((duration, fid, p["url"]))
    assert valid
    overlap, fid, url = sorted(valid, key=lambda x: (-x[0], x[1]))[0]
    blob, response = bounded(url, allow_redirects=True, prefix=256)
    day = ti.date().isoformat()
    noaa, official = bounded(f"{NOAA}/ais-{day}.parquet", prefix=16)
    return dict(grd_title=name, raw_title=fid, seconds_overlap=overlap,
                raw_alternatives=len(valid), archive=url, anonymous=response,
                actual_zip_prefix=blob.startswith(b"PK"), official_NOAA_range=official,
                official_NOAA_PAR1_prefix=noaa.startswith(b"PAR1"))


def survey():
    meta, info = bounded(f"{PROVIDER}/tree/{REVISION}/chips")
    rf, rinfo = bounded(RF_L0, {"recursive": "false", "limit": 300})
    assert not info["next_page"] and not rinfo["next_page"]
    names = sorted(x["path"].split("/")[-1] for x in json.loads(meta) if x["type"] == "directory")
    fields = [STANDARD.fullmatch(p).groups() for p in names]
    assert len(set(names)) == len(names)
    echoes = [m.groups() for item in json.loads(rf) if item["type"] == "directory"
              for m in (ECHO.fullmatch(item["path"]),) if m is not None]
    takes = {(orbit, take.lower()) for _, _, orbit, take in fields}
    intersect = sorted(takes & {(orbit, take) for platform, _, _, orbit, take in echoes if platform == "a"})
    time_overlap = []
    for name, (start, end, orbit, take) in zip(names, fields, strict=True):
        for platform, lo, hi, raw_orbit, raw_take in echoes:
            if (platform, raw_orbit, raw_take) != ("a", orbit, take.lower()):
                continue
            a, b, x, y = map(instant, (start, end, lo, hi))
            time_overlap.append(dict(grd=name, raw_window=[lo, hi],
                clock_overlap_seconds=max(0., (min(b, y) - max(a, x)).total_seconds()),
                time_gap_seconds=max(0., (max(a, x) - min(b, y)).total_seconds())))
    samples = [names[i * (len(names)-1) // 4] for i in range(5)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(asf_pair, samples))
    return dict(grd_revision=REVISION, focus_product_dirs=len(names), distinct_orbit_datatake=len(takes),
                distinct_utc_dates=len({start[:8] for start, *_ in fields}),
                date_span=[fields[0][0][:8], max(x[1][:8] for x in fields)],
                source_grd_dir_names_digest=sha256("\n".join(names).encode()).hexdigest(),
                rf_echo_groups=len(echoes), matching_rf_datatakes=intersect, datatake_clock_check=time_overlap,
                selected_quantile_label="five equally spaced indices of sorted product identifiers",
                tested=result, archive_fetched=False, no_individual_reference_read=True,
                formal_confirmation_scored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    receipt = HERE / "receipt.json"
    if receipt.exists() != args.verify:
        parser.error("Check existing receipt")
    value = survey()
    body = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    if args.verify:
        assert body == receipt.read_bytes()
        (HERE / "verification.json").write_bytes((json.dumps(
            {"byte_exact": True, "sha256": sha256(body).hexdigest()}, indent=2) + "\n").encode())
    else:
        receipt.write_bytes(body)
    print(value["focus_product_dirs"], value["distinct_orbit_datatake"], value["matching_rf_datatakes"])
    for q in value["tested"]:
        print(q["raw_title"], q["seconds_overlap"], q["anonymous"]["route"], q["official_NOAA_range"]["status"])


if __name__ == "__main__":
    main()

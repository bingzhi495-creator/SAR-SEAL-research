"""Compare real timestamped USGS CoastCam snapshots with Sentinel-1 Level-0."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
import requests


HERE = Path(__file__).resolve().parent
INDEX = "https://www.sciencebase.gov/catalog/item/67a4c1c8d34e63325c2b7a01?format=json"
CAL = "https://www.sciencebase.gov/catalog/item/67a4c0c3d34e63325c2b79fa?format=json"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
WINDOWS = (("A", "2021-03-01", "2021-07-01"), ("B", "2021-03-01", "2021-07-01"),
           ("A", "2023-02-01", "2023-08-01"), ("A", "2024-01-01", "2024-10-01"))
POINT = "-69.9704,41.891"
TAKE_SECONDS = 180


def read(url, cap, params=None, prefix=False):
    with requests.get(url, params=params, stream=True, timeout=(6, 22),
                      allow_redirects=False, auth=lambda req:req) as res:
        body = res.raw.read(cap if prefix else cap+1, decode_content=True)
        if res.status_code != 200 or len(body) > cap:
            raise ValueError((res.status_code, len(body), url))
        return body, dict(url=res.url, status=res.status_code, bytes=len(body), sha256=sha256(body).hexdigest())


def usgs():
    b, index = read(INDEX, 60000)
    files = json.loads(b)["files"]
    by_name = {f["name"]: f for f in files}
    source = by_name["CACO02_imagery.csv"]
    b, evidence = read(source["url"], 9_200_000)
    assert len(b) == source["size"]
    reader = csv.DictReader(StringIO(b.decode("utf-8-sig")))
    rows = 0
    snaps = {}
    coverage = Counter()
    for row in reader:
        rows += 1
        file = row["SourceFile"].rsplit("/", 1)[-1]
        if not file.endswith(".snap.jpg"):
            continue
        epoch = int(file.split(".", 1)[0])
        stamp = datetime.fromisoformat(row["DateTimeOriginal"]).replace(tzinfo=timezone.utc)
        assert epoch == int(stamp.timestamp())
        camera = file.split(".")[-3]
        snaps.setdefault(epoch, set()).add(camera)
        coverage[(str(stamp.year), camera)] += 1
    canon = []
    for f in files:
        if f["name"].endswith(".snap.jpg"):
            b, evidence_image = read(f["url"], 450000)
            assert len(b) == f["size"]
            with Image.open(BytesIO(b)) as im:
                im.load()
                canon.append(dict(evidence=evidence_image, dimensions=im.size, format=im.format,
                                  filename=f["name"], epoch=int(f["name"].split(".", 1)[0])))
    b, cal = read(CAL, 40000)
    calibration = [x["name"] for x in json.loads(b)["files"] if x["name"].endswith(".zip")]
    return snaps, dict(index=index, complete_csv=evidence, csv_rows=rows, controls=canon,
                       first_snapshot_epoch=min(snaps), last_snapshot_epoch=max(snaps),
                       snapshots_by_year_and_camera={"/".join(k): v for k,v in sorted(coverage.items())},
                       calibration_manifest=cal, calibration_lists_intrinsic_and_extrinsic=any("_IO" in k for k in calibration)
                       and any("_EO" in k for k in calibration))


def cmr(window):
    platform, lower, upper = window
    params = {"provider":"ASF", "short_name":"SENTINEL-1"+platform+"_RAW", "page_size":200, "point":POINT,
              "temporal":lower+"T00:00:00Z,"+upper+"T00:00:00Z"}
    raw, evidence = read(CMR, 400000, params)
    content = json.loads(raw)
    assert content["hits"] == len(content["items"])
    scenes = []
    for item in content["items"]:
        granule = item["umm"]
        if not granule["GranuleUR"].startswith("S1"+platform+"_IW_RAW"):
            continue
        interval = granule["TemporalExtent"]["RangeDateTime"]
        times = [interval[x+"DateTime"] for x in ("Beginning", "Ending")]
        asset, = {x["URL"] for x in granule["RelatedUrls"] if x["Type"]=="GET DATA" and x["URL"].endswith(".zip")}
        scenes.append(dict(id=item["meta"]["concept-id"], product=granule["GranuleUR"], times=times, asset=asset))
    return scenes, evidence


def data_delivery(url):
    handoffs = []
    for _ in range(4):
        with requests.get(url, headers={"Range":"bytes=0-255"}, stream=True, timeout=(6, 9),
                          allow_redirects=False, auth=lambda req:req) as r:
            handoffs.append([urlsplit(url).hostname, r.status_code])
            if r.status_code in (301, 302, 303, 307, 308):
                url = r.headers["Location"]
                if urlsplit(url).scheme != "https":
                    raise ValueError("Unexpected product redirect")
            else:
                b = r.raw.read(256, decode_content=True)
                return dict(handoffs=handoffs, last_prefix_bytes=len(b), raw_zip_magic=b.startswith(b"PK\x03\x04"))
    return dict(handoffs=handoffs, last_prefix_bytes=0, raw_zip_magic=False)


def run():
    with ThreadPoolExecutor(5) as pool:
        optical = pool.submit(usgs)
        radar = [pool.submit(cmr, window) for window in WINDOWS]
        groups = [future.result() for future in radar]
        snapshots, optical_evidence = optical.result()
    epoch = sorted(snapshots)
    for group, _ in groups:
        for scene in group:
            start, stop = (datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp() for t in scene["times"])
            nearest = bisect_left(epoch, (start+stop)/2)
            time = min(epoch[max(0,nearest-1):nearest+1], key=lambda t:max(start-t, t-stop, 0))
            scene.update(nearest_snapshot_epoch=time, cameras=sorted(snapshots[time]),
                         snapshot_gap_seconds=round(max(start-time, time-stop, 0), 6))
    nearest = sorted([scene for group,_ in groups for scene in group], key=lambda row:row["snapshot_gap_seconds"])
    with ThreadPoolExecutor(2) as pool:
        delivery = list(pool.map(data_delivery, (x["asset"] for x in nearest[:2])))
    return dict(usgs=optical_evidence, cmr_groups=[dict(request=evidence, iw_records=len(scenes)) for scenes,evidence in groups],
                closest_public_metadata=nearest[:5], anonymous_delivery=delivery,
                within_180_seconds=sum(scene["snapshot_gap_seconds"]<=TAKE_SECONDS for scene in nearest),
                snapshots_reviewed_for_vessel_count=0, matched_scientific_samples=0, formal_area_km2=0)


if __name__ == "__main__":
    (HERE / "receipt.json").write_text(json.dumps(run(), indent=2, allow_nan=False)+"\n", encoding="utf-8")

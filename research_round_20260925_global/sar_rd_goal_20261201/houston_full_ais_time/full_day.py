"""Stream the official whole AIS day and audit exact catalogue-time association."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import monotonic, sleep

import requests
from shapely import from_wkb, make_valid
from shapely.geometry import Point, Polygon, shape
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "houston_public_reference"))
from probe import AIS, catalogue, civilian, interval

PAIR = PUBLIC / "houston_056f_exact_grd_pair" / "receipt.json"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
SIZE = 186_214_844
ETAG = "0x8DE89A8F1B5C9EB"
SPAN = 4 * 1024 * 1024
TIMEOUT = (8, 28)


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def json_get(client, url, params=None):
    response = client.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    if len(response.content) > 4_000_000:
        raise ValueError("Catalogue metadata response exceeded the fixed read bound")
    return response.json()


def utc(text):
    result = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return result if result.tzinfo else result.replace(tzinfo=timezone.utc)


def scope():
    baseline = json.loads(PAIR.read_bytes())
    query = dict(collection_concept_id="C2709161906-ASF",
                 temporal="2025-01-02T00:18:44Z,2025-01-02T00:19:27Z",
                 bounding_box="-95.325,29.250,-94.700,29.800", page_size=100)
    with session() as client:
        raw, slc, domain = catalogue(client)
        grd = json_get(client, baseline["focused_grd"]["earth_search_item"])
        bursts = json_get(client, CMR, query)
    if bursts["hits"] != len(bursts["items"]) or not bursts["items"]:
        raise ValueError("Incomplete ASF burst catalogue")
    if grd["id"] != baseline["focused_grd"]["product"][:-5]:
        raise ValueError("Paired focused product identity changed")
    strong = domain.intersection(make_valid(shape(grd["geometry"])))
    if strong.is_empty:
        raise ValueError("No three-product intersection")
    grd_time = tuple(utc(baseline["focused_grd"][k]) for k in ("start_utc", "end_utc"))
    catalog = []
    for item in bursts["items"]:
        umm = item["umm"]
        label = umm["GranuleUR"]
        if not label.endswith("_VV_E15D-BURST"):
            continue
        doc = umm["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
        polygons = [Polygon([(p["Longitude"],p["Latitude"]) for p in g["Boundary"]["Points"]])
                    for g in doc["GPolygons"]]
        if len(polygons) != 1:
            raise ValueError("Unexpected geometry of targeted catalogue burst")
        piece = strong.intersection(make_valid(polygons[0]))
        if piece.is_empty:
            continue
        dates = umm["TemporalExtent"]["RangeDateTime"]
        limit = tuple(utc(dates[k]) for k in ("BeginningDateTime", "EndingDateTime"))
        catalog.append((label,item["meta"]["concept-id"],piece,limit))
    if not catalog:
        raise ValueError("No paired catalogue bursts in the geometric selection")
    return domain, strong, interval(raw), interval(slc), grd_time, sorted(catalog), query


def pull(start):
    end = min(start + SPAN, SIZE) - 1
    header = {"Range": f"bytes={start}-{end}", "If-Match": ETAG, "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            with session() as client, client.get(AIS, headers=header, timeout=TIMEOUT,
                                                  stream=True) as response:
                if response.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"temporary HTTP {response.status_code}")
                if (response.status_code != 206 or response.headers.get("Content-Range") !=
                        f"bytes {start}-{end}/{SIZE}" or response.headers.get("ETag") != ETAG):
                    raise ValueError("Source range, revision, or whole length changed")
                body = b"".join(response.iter_content(256 * 1024))
                if len(body) != end - start + 1:
                    raise requests.ConnectionError("incomplete official range")
                return body
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, requests.exceptions.ChunkedEncodingError):
            if attempt == 2:
                raise
            sleep(1 + attempt)


def lines(stats, state):
    context = zstandard.ZstdDecompressor()
    decoder = context.decompressobj()
    partial = b""
    cipher = sha256()
    offsets = list(range(0, SIZE, SPAN))
    with ThreadPoolExecutor(max_workers=4) as workers:
        pending = {offset: workers.submit(pull,offset) for offset in offsets[:4]}
        for i, offset in enumerate(offsets):
            wire = pending.pop(offset).result()
            if i + 4 < len(offsets):
                upcoming = offsets[i + 4]
                pending[upcoming] = workers.submit(pull,upcoming)
            cipher.update(wire)
            stats["source_bytes"] += len(wire)
            state["prefix"] = i == 0
            while wire:
                chunk = decoder.decompress(wire)
                wire = decoder.unused_data if decoder.eof else b""
                state['ends_at_frame_boundary'] = decoder.eof
                if decoder.eof:
                    stats["complete_zstandard_frames"] += 1
                    decoder = context.decompressobj()
                physical = (partial + chunk).split(b"\n")
                partial = physical.pop()
                for line in physical:
                    yield line.decode("utf-8-sig") + "\n"
            if (i+1) % 8 == 0:
                print(f"Official contiguous bytes verified: {stats['source_bytes']}; rows parsed: {stats['rows']}",flush=True)
    if partial:
        yield partial.decode("utf-8-sig")
    if stats["source_bytes"] != SIZE or not stats["complete_zstandard_frames"]:
        raise ValueError("Day stream failed its completion check")
    if not state.get("ends_at_frame_boundary"):
        raise ValueError("Incomplete compressed frame at end of day")
    state["sha256"] = cipher.hexdigest()


def nearby_tracks(domain, raw_time):
    middle = raw_time[0] + (raw_time[1] - raw_time[0]) / 2
    start = (middle - timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    end = (middle + timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    west, south, east, north = domain.buffer(.018).bounds
    stats, state = Counter(), {}
    all_records, prefix = defaultdict(set), defaultdict(set)
    records = csv.reader(lines(stats,state), strict=True)
    columns = [re.sub("[^a-z]", "", x.casefold()) for x in next(records)]
    fields = (("mmsi",),("basedatetime",),("longitude","lon"),("latitude","lat"),("vesseltype",),("sog","speedoverground"))
    ix = [columns.index(next(name for name in names if name in columns)) for names in fields]
    for row in records:
        stats["rows"] += 1
        stats["rows_in_first_four_mib"] += int(state["prefix"])
        if len(row) != len(columns):
            stats["malformed"] += 1
            continue
        stamp = row[ix[1]].replace("T", " ")
        if not start <= stamp[:19] <= end:
            continue
        stats["national_near_time_rows"] += 1
        stats["national_near_time_rows_prefix"] += int(state["prefix"])
        try:
            when = utc(stamp).timestamp()
            x, y = float(row[ix[2]]), float(row[ix[3]])
        except ValueError:
            stats["invalid_near_time_coordinates_or_time"] += 1
            continue
        if abs(when - middle.timestamp()) > 180 or not (west <= x <= east and south <= y <= north):
            continue
        key = row[ix[0]].strip()
        if len(key) != 9 or not key.isascii() or not key.isdecimal():
            stats["invalid_near_time_identity"] += 1
            continue
        try:
            vessel_type = int(row[ix[4]])
        except ValueError:
            vessel_type = -1
        try:
            moving = float(row[ix[5]]) >= 1.
        except ValueError:
            moving = False
        datum = when, x, y, vessel_type, moving
        all_records[key].add(datum)
        if state["prefix"]:
            prefix[key].add(datum)
    if stats["malformed"] or not state.get("sha256"):
        raise ValueError(f"Cannot label day archive complete: malformed count {stats['malformed']}")
    return all_records, prefix, dict(stats), state["sha256"]


def associations(tracks, piece, limits):
    left,right = (x.timestamp() for x in limits)
    middle = (left + right) / 2
    keys = ("direct","nearest30","bilateral30","bilateral60","bilateral120")
    matched = {key:{} for key in keys}
    for identifier, unsorted in tracks.items():
        rows = sorted(unsorted)
        types = {r[3] for r in rows}
        if len(types) != 1 or civilian(next(iter(types))) is None:
            continue
        if len({r[0] for r in rows}) != len(rows):
            continue
        contained = [r for r in rows if piece.covers(Point(r[1], r[2]))]
        choices = {"direct": [r for r in contained if left <= r[0] <= right],
                   "nearest30": [r for r in contained if abs(r[0] - middle) <= 30]}
        for group, selected in choices.items():
            if selected:
                matched[group][identifier] = min(selected,key=lambda r:abs(r[0]-middle))[4]
        before = [r for r in rows if r[0] <= middle]
        after = [r for r in rows if r[0] > middle]
        if not before or not after:
            continue
        a,b = before[-1],after[0]
        gap = max(middle-a[0],b[0]-middle)
        ratio = (middle-a[0])/(b[0]-a[0])
        point = Point(a[1]+ratio*(b[1]-a[1]),a[2]+ratio*(b[2]-a[2]))
        if not piece.covers(point):
            continue
        for threshold in (30,60,120):
            if gap <= threshold:
                matched[f"bilateral{threshold}"][identifier] = a[4] and b[4]
    selected = [matched[k] for k in ("direct","nearest30","bilateral60")]
    matched["tight_union"] = {identity:any(x.get(identity,False) for x in selected)
                              for identity in set().union(*selected)}
    return matched


def brief(mapping):
    return {key: {"civil":len(value),"civil_1kn":sum(value.values())} for key,value in mapping.items()}


def wait_for_chart(path, maximum):
    deadline = monotonic() + maximum
    while not path.is_file() and monotonic() < deadline:
        sleep(min(2, max(0, deadline-monotonic())))
    if not path.is_file():
        return None, None
    encoded = path.read_bytes()
    if len(encoded) > 20_000_000:
        raise ValueError("Expected a geographically clipped chart mask")
    geometry = from_wkb(encoded)
    if not geometry.is_valid or geometry.is_empty:
        raise ValueError("Chart mask geometry must be valid and nonempty")
    xmin,ymin,xmax,ymax = geometry.bounds
    if not (-97 < xmin < xmax < -92 and 27 < ymin < ymax < 31):
        raise ValueError("Chart geometry is outside Houston WGS84 limits")
    return geometry, sha256(encoded).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-mask", type=Path, help="optional official conservative WGS84 water-mask WKB")
    parser.add_argument("--chart-wait", type=int, choices=range(0, 121), default=0, metavar="SECONDS")
    args = parser.parse_args()
    domain, strong, raw, slc, grd, bursts, query = scope()
    geometry = sha256(domain.wkb+strong.wkb)
    samples = []
    for label, identifier, piece, limits in bursts:
        geometry.update(piece.wkb)
        geometry.update(str(limits).encode("ascii"))
        samples.append(dict(name=label,reference=identifier,times=[x.isoformat() for x in limits]))
    lock = dict(protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                geometry_sha256=geometry.hexdigest(), code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), burst_query=query,
                bursts=samples, source=AIS, etag=ETAG, source_bytes=SIZE, formal_scored=False)
    path = HERE/"lock.json"
    path.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8",newline="\n")
    data, prefix, stats, checksum = nearby_tracks(domain,raw)
    chart, mask_hash = None,None
    if args.chart_mask:
        print("Official day verified; binding independent chart mask before associations.",flush=True)
        chart, mask_hash = wait_for_chart(args.chart_mask,args.chart_wait)
        lock["chart_mask_wkb_sha256"] = mask_hash
        path.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf8",newline="\n")
    models = {}
    for tag, piece, limits in [("legacy_raw",domain,raw),("legacy_slc",domain,slc),
                               ("common_raw",strong,raw),("common_grd",strong,grd)]:
        models[tag] = dict(prefix=brief(associations(prefix,piece,limits)),
                           whole_day=brief(associations(data,piece,limits)))
    if chart is not None:
        models["common_grd_chart"] = dict(prefix=brief(associations(prefix,strong.intersection(chart),grd)),
                                          whole_day=brief(associations(data,strong.intersection(chart),grd)))
    per_burst, unique, chart_unique = {}, defaultdict(bool), defaultdict(bool)
    for label, identifier, piece, limits in bursts:
        match = associations(data,piece,limits)
        per_burst[label] = brief(match)
        for key,value in match["tight_union"].items():
            unique[key] |= value
        if chart is not None:
            chart_match = associations(data,piece.intersection(chart),limits)
            per_burst[label]["official_chart_tight"] = brief(chart_match)["tight_union"]
            for key,value in chart_match["tight_union"].items():
                chart_unique[key] |= value
    result = dict(lock_sha256=sha256(path.read_bytes()).hexdigest(), source_sha256=checksum,
                  source_whole_day_read=True, transfer=stats, references=models, per_burst=per_burst,
                  unique_burst_tight=dict(civil=len(unique),civil_1kn=sum(unique.values())),
                  unique_chart_burst_tight=None if chart is None else dict(civil=len(chart_unique),civil_1kn=sum(chart_unique.values())),
                  individual_records_written=0, actual_rd_searched_km2=None, formal_scored=False)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({"counts":models,"bursts":len(bursts),"burst_union":result["unique_burst_tight"]}),flush=True)


if __name__ == "__main__":
    main()

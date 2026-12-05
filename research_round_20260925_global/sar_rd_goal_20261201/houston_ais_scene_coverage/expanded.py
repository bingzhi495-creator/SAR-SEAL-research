"""Evaluate anonymous same-burst timing on a broader frozen Houston chart scope."""
import argparse
from collections import defaultdict
import csv
from datetime import timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

import shapely
from shapely.geometry import shape
import zstandard

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASELINE = PUBLIC / "houston_full_ais_time"
SOURCE = PUBLIC / "houston_056f_exact_grd_pair" / "receipt.json"
sys.path[:0] = [str(BASELINE), str(PUBLIC / 'west_seed_consensus')]
from early_reference import utm
from full_day import AIS, ETAG, SPAN, associations, brief, pull, utc, wait_for_chart


def frozen_scope(mask, burst_file):
    chart, chart_hash = wait_for_chart(mask, 0)
    if chart is None:
        raise FileNotFoundError("Independent official chart mask is required")
    metadata = burst_file.read_bytes()
    entries = json.loads(metadata)["features"]
    known = json.loads((PUBLIC/"houston_iw_burst_area"/"result.json").read_bytes())
    if len(entries) != 27 or len(known["burst_receipts"]) != 27:
        raise ValueError("Expected all 27 verified paired burst geometries")
    if len({(f["properties"]["iw"],f["properties"]["burst"]) for f in entries}) != 27:
        raise ValueError("Duplicate frozen burst")
    to_meters = lambda xy: utm(xy[:, 0], xy[:, 1], 15)
    records = []
    error = 0.
    for feature in entries:
        p = feature["properties"]
        geom = shape(feature["geometry"])
        error = max(error,abs(shapely.transform(geom,to_meters).area/1e6-p["nominal_clip_km2"]))
        record = ((p["iw"],p["burst"]),geom.intersection(chart),
                  tuple(utc(p[key]) for key in ("start_utc","end_utc")))
        records.append(record)
    # The inverse-UTM WGS84 interchange permits at most ten square meters of visible reprojection error.
    if error > 1e-5:
        raise ValueError(f"WGS84 nominal geometry does not match earlier area: {error}")
    return chart,chart_hash,records,sha256(metadata).hexdigest(),error


def prefix_records(chart, middle):
    west,south,east,north = chart.buffer(.018).bounds
    lo = (middle-timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    hi = (middle+timedelta(seconds=180)).strftime("%Y-%m-%d %H:%M:%S")
    wire = pull(0)
    if len(wire) != SPAN:
        raise ValueError("The validated official prefix must be 4 MiB")
    context = zstandard.ZstdDecompressor()
    left = wire
    pieces = []
    while left:
        decoder = context.decompressobj()
        pieces.append(decoder.decompress(left))
        left = decoder.unused_data if decoder.eof else b""
    decoded = b"".join(pieces).rsplit(b"\n",1)[0]
    reader = csv.reader(io.StringIO(decoded.decode("utf-8-sig"),newline=""),strict=True)
    columns = [re.sub("[^a-z]","",name.casefold()) for name in next(reader)]
    fields = (("mmsi",),("basedatetime",),("longitude","lon"),("latitude","lat"),("vesseltype",),("sog","speedoverground"))
    m,t,x,y,v,s = (columns.index(next(key for key in keys if key in columns)) for keys in fields)
    tracks = defaultdict(set)
    national = count = 0
    for row in reader:
        count += 1
        stamp = row[t].replace("T"," ")
        if not lo <= stamp[:19] <= hi:
            continue
        national += 1
        try:
            when,lon,lat = utc(stamp).timestamp(),float(row[x]),float(row[y])
        except ValueError:
            continue
        identity = row[m].strip()
        if (abs(when-middle.timestamp())>180 or not (west<=lon<=east and south<=lat<=north)
                or len(identity)!=9 or not identity.isascii() or not identity.isdecimal()):
            continue
        try:
            vessel_type=int(row[v])
        except ValueError:
            vessel_type=-1
        try:
            moving=float(row[s])>=1
        except ValueError:
            moving=False
        tracks[identity].add((when,lon,lat,vessel_type,moving))
    return tracks,dict(rows=count,national_near_time_rows=national,
                       source_bytes=len(wire),prefix_sha256=sha256(wire).hexdigest())


def infer_prefix_guarantee(stats):
    full_location = BASELINE / "results.json"
    if not full_location.is_file():
        return dict(status="whole_archive_comparison_pending")
    full = json.loads(full_location.read_bytes())
    t=full["transfer"]
    if stats["rows"]!=t["rows_in_first_four_mib"] or stats["national_near_time_rows"]!=t["national_near_time_rows_prefix"]:
        raise ValueError("Independent prefix differs from the complete scan's prefix")
    complete = bool(full["source_whole_day_read"] and t["national_near_time_rows"]==stats["national_near_time_rows"])
    return dict(status="complete_for_selected_time" if complete else "partial_time_window",
                target_time_count_full=t["national_near_time_rows"], full_source_sha256=full["source_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart_mask",type=Path)
    parser.add_argument("burst_geojson",type=Path)
    args=parser.parse_args()
    chart,mask_digest,bursts,burst_digest,error=frozen_scope(args.chart_mask,args.burst_geojson)
    pair=json.loads(SOURCE.read_bytes())
    begin,end=(utc(pair["raw"][k]) for k in ("catalogue_start_utc","catalogue_end_utc"))
    center=begin+(end-begin)/2
    lock=dict(chart_sha256=mask_digest,burst_sha256=burst_digest,source=AIS,etag=ETAG,
              max_baseline_clip_difference_km2=error,admission_time_center=center.isoformat(),
              admission_seconds_each_side=180,
              protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())
    filename=HERE/"lock.json"
    filename.write_text(json.dumps(lock,indent=2)+"\n",encoding="utf-8",newline="\n")
    tracks,stats=prefix_records(chart,center)
    by_band={iw:defaultdict(bool) for iw in ("IW1","IW2","IW3")}
    union=defaultdict(bool)
    detailed={}
    for (iw,burst),piece,limits in bursts:
        match=associations(tracks,piece,limits)
        detailed[f"{iw}_{burst}"]=brief(match)
        for key,moving in match["tight_union"].items():
            by_band[iw][key] |= moving
            union[key] |= moving
    coverage=dict(prefix=stats,prefix_time_completeness=infer_prefix_guarantee(stats),per_burst=detailed,
                  per_iw=brief(by_band),all_bursts=brief({"unique_tight":union})["unique_tight"],
                  formal_scored=False,individual_records_written=0,actual_rd_search_area_km2=None,
                  lock_sha256=sha256(filename.read_bytes()).hexdigest())
    (HERE/"results.json").write_text(json.dumps(coverage,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({k:coverage[k] for k in ("prefix","prefix_time_completeness","per_iw","all_bursts")}),flush=True)


if __name__=="__main__":
    main()

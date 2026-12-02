"""Read partial chronological NOAA CSV stream and admit already historical civil points."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import csv
import io
import json

import numpy as np
from pyproj import Transformer
import requests
import shapely
from shapely.geometry import Point, shape
from shapely.ops import transform
import zstandard

from qualify import DATA, HERE
from reference import category, hydro


URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-12.csv.zst"
CAP = 32 * 1024**2
BLOCK = 1 * 1024**2
UTC = timezone.utc


def data_window(common, epoch):
    mid = datetime.fromtimestamp(epoch, UTC).replace(tzinfo=None)
    lo, hi = np.datetime64(mid,"s") - np.timedelta64(180,"s"), np.datetime64(mid,"s") + np.timedelta64(180,"s")
    lower = str(lo).replace("T"," ")
    upper = str(hi).replace("T"," ")
    guard = str(hi + np.timedelta64(15,"m")).replace("T"," ")
    x0,y0,x1,y1 = np.array(common.bounds)+[-.04,-.04,.04,.04]
    tracks=defaultdict(set)
    codec=zstandard.ZstdDecompressor().decompressobj()
    pending=b""
    headers=None
    stats = Counter()
    times = []
    compressed_hash = sha256()
    size = None
    local = DATA/"savannah"/"noaa_first_32m.zst.part"
    if not local.exists():
        with requests.get(URL, params={"prefix_bytes":CAP},headers={"Range":f"bytes=0-{CAP-1}","Accept-Encoding":"identity"},
                          auth=lambda r:r,timeout=40,stream=True) as src:
            src.raise_for_status()
            response_range=src.headers["Content-Range"]
            assert src.status_code==206 and response_range.startswith(f"bytes 0-{CAP-1}/")
            part=local.with_suffix(".tmp")
            with part.open("wb") as output:
                for buf in src.iter_content(262144):
                    output.write(buf)
                    assert output.tell()<=CAP
            assert part.stat().st_size==CAP
            (local.parent/"prefix_range.txt").write_text(response_range)
            part.replace(local)
    assert local.stat().st_size==CAP
    size=int((local.parent/"prefix_range.txt").read_text().split("/")[-1])
    # Only complete lines after verified HTTP ranges are passed to the CSV reader.
    # A finite prefix cannot prove that a later block contains no late records.
    for start in range(0, CAP, BLOCK):
        end=start+BLOCK-1
        with local.open("rb") as stream:
            stream.seek(start)
            raw=stream.read(BLOCK)
        assert len(raw)==BLOCK
        compressed_hash.update(raw)
        decoded = pending + codec.decompress(raw)
        rows, pending = decoded.rsplit(b"\n",1)
        reader=csv.reader(io.StringIO(rows.decode("utf-8-sig")))
        if headers is None:
            headers=next(reader)
            expected=["mmsi","base_date_time","longitude","latitude","vessel_type"]
            ix=[headers.index(k) for k in expected]
        chunk_times=[]
        for row in reader:
            assert len(row)==len(headers)
            time=row[ix[1]]
            chunk_times.append(time)
            if not lower<=time<=upper:
                continue
            stats["source_rows_in_time_window"]+=1
            x, y = float(row[ix[2]]),float(row[ix[3]])
            if not (x0<=x<=x1 and y0<=y<=y1):
                continue
            stats["time_and_padded_bbox_rows"]+=1
            try:
                code=int(row[ix[4]])
            except ValueError:
                code=-1
            ts=datetime.fromisoformat(time).replace(tzinfo=UTC).timestamp()
            tracks[row[ix[0]]].add((ts,x,y,category(code)))
        stats["complete_source_rows_in_prefix"]+=len(chunk_times)
        times.append((min(chunk_times),max(chunk_times)))
        if times[-1][0]>guard:
            break
    assert times[0][0] < lower
    info=dict(transmitted_compressed_bytes=(start+BLOCK),source_compressed_bytes=size,
              sha256_of_contiguous_source_prefix=compressed_hash.hexdigest(),
              scanned_complete_rows=int(stats["complete_source_rows_in_prefix"]),
              matching_time_rows=int(stats["source_rows_in_time_window"]),
              time_and_padded_bbox_rows=int(stats["time_and_padded_bbox_rows"]),
              min_utc_seen=min(k[0] for k in times),max_utc_seen=max(k[1] for k in times),
              final_block_earliest_utc=times[-1][0],last_block_entirely_after_target_window=times[-1][0]>upper,
              whole_day_checksum_validated=False,
              population_complete=False)
    return tracks, info


def admit_common():
    meta=json.loads((HERE/"radar_supplement.json").read_bytes())
    common=shape(json.loads((DATA/"savannah/newark/common_geometry.geojson").read_bytes()))
    t0=datetime.fromisoformat(meta["start_utc"].replace("Z","+00:00")).timestamp()
    begin,end=t0+np.array(meta["tx_first_last_s"])
    mid=(begin+end)/2
    tracks,info=data_window(common,mid)
    toarea=Transformer.from_crs(4326,5070,always_xy=True).transform
    water=hydro(transform(toarea,shapely.segmentize(common,.0001)),toarea)
    definitions=["bracket_30s","bracket_60s","bracket_120s","direct_during_full_aperture"]
    results={k:{"common":Counter(),"charted_water":Counter()} for k in definitions}
    bracket_separations = defaultdict(list)
    for obs in tracks.values():
        cats={r[3] for r in obs}
        if len(cats)!=1 or "unconfirmed" in cats:
            continue
        cat=next(iter(cats))
        rows=sorted(obs)
        ts=np.array([r[0] for r in rows])
        if len(set(ts))!=len(ts):
            continue
        xy=np.array([r[1:3] for r in rows])
        insert=np.searchsorted(ts,mid)
        for rule in definitions:
            if rule.startswith("direct"):
                idx=np.flatnonzero((ts>=begin)&(ts<=end))
                if not len(idx):continue
                point=xy[idx[np.argmin(abs(ts[idx]-mid))]]
            else:
                sec=int(rule.split("_")[1][:-1])
                if not 0<insert<len(ts) or max(mid-ts[insert-1],ts[insert]-mid)>sec:continue
                point=xy[insert-1]+(xy[insert]-xy[insert-1])*(mid-ts[insert-1])/(ts[insert]-ts[insert-1])
            if not common.covers(Point(point)):continue
            results[rule]["common"][cat]+=1
            if water.covers(Point(toarea(*point))):
                results[rule]["charted_water"][cat]+=1
                if not rule.startswith("direct"):
                    bracket_separations[rule].append(float(ts[insert]-ts[insert-1]))
    counts={}
    for rule,scopes in results.items():
        g=bracket_separations[rule]
        counts[rule]={k:{"total":sum(c.values()),"civil_types":dict(c)} for k,c in scopes.items()}
        counts[rule]["water_bracket_gap_s_range"]=[min(g),max(g)] if g else None
    return dict(acquisition_start_utc=meta["start_utc"],whole_aperture_mid_utc=datetime.fromtimestamp(mid,UTC).isoformat(),
                qualified_time_reference="first/last measured CPHD transmit epoch arithmetic midpoint; full aperture only",
                source_broadcast_points=URL,source_attribute_definition="https://www.fisheries.noaa.gov/inport/item/77594",
                source_license="CC0 1.0",broad_civil_classes="fishing, towing/tug, passenger, cargo, tanker; stable observed group",
                read_coverage=info,nominal_charted_water_km2=water.area/1e6, nominal_water_source="Census TIGER/Line 2024 AREAWATER",
                subject_to_antennas_hull_and_motion_uncertainty=True,reference=counts,radar_search_km2=None,
                detection_precision=None,scored_recall=None)


if __name__=="__main__":
    result=admit_common()
    (HERE/"references.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


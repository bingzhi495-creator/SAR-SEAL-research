"""Time-align official Danish AIS with ordinary, completed RD development positions."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
from zipfile import ZipFile
import zlib

import numpy as np

import requests
import shapely

from geometry import Support, one_to_one, track_position

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0,str(PUBLIC/"west_independent_reference_followup"))
from probe import ArchiveBytes, DMA, local_product_extent, read_inventory

sys.path.insert(0,str(PUBLIC/"range_band_randomized_control"))
from audit import ordinary

DAYS = ("20240403","20241026")
CAP = 160 << 20
CATEGORIES = {"Cargo","Fishing","Passenger","Tanker","Tug"}
COHORTS = ("local_triangle","near_60m","near_90m","triangle_and_nominal")


def read(path):
    return json.loads(ordinary(path).read_bytes())


def source_product(receipt):
    product=receipt.get("raw_product")
    if product is not None:
        return product
    assert receipt["date"] == "20240403"
    assert receipt["source"].endswith("s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr")
    return "S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0"


def packet_times(path, product, roster):
    info = read(path)
    assert source_product(info) == product
    members = {int(r["index"]):r for r in info["groups"]}
    times = {}
    for index in roster:
        b=members[index]
        assert b["swath"] == "IW3" and b["end_basis"] == "last_measured_packet"
        start, stop = [datetime.fromisoformat(b[k].replace("Z","+00:00")) for k in ("first_utc","last_utc")]
        assert start.tzinfo and stop.tzinfo and 0.8 < (stop-start).total_seconds() < .9
        times[index]=(start.timestamp()+stop.timestamp())/2.
    assert np.all(np.diff(list(times.values())) > 0)
    return times


def support_registrations(day, data, project):
    base=PUBLIC/"scandinavia_candidate_union"
    stat=read(base/"blind.json")["dates"][day]
    old=read(base/f"results_{day}.json")
    manifest=read(project/("denmark_rd_blind_search/blind_search.json" if day==DAYS[0]
                           else "october_independent_pass/domain.json"))
    path=ordinary(data/"scandinavia_candidate_union"/f"blind_{day}.npz")
    digest = sha256(path.read_bytes()).hexdigest()
    assert stat["blind_hash"] == digest
    with np.load(path,allow_pickle=False) as bank:
        data_by_arm={k:bank[k] for k in ("classic_low","cnn_low","mixed_low","classic_after","cnn_after","union_after")}
        core=bank["core"]
    assert len(core)==stat["counts"]["core"] and set(core[:,0]) == set(manifest["groups"])
    assert all(len(rows) == stat["counts"][arm] and np.isfinite(rows).all() for arm,rows in data_by_arm.items())
    counts, from_parts = {}, {}
    for block in manifest["parts"]:
        group=block["group"]
        cells=core[core[:,0]==group,1:]
        lengths=[int(part["searched_cells"]) for part in block["parts"]]
        assert len(cells)==sum(lengths) and np.isfinite(cells).all()
        from_parts[group]=Support(np.split(cells,np.cumsum(lengths)[:-1]))
        counts[group]=len(cells)
    crs=32633 if day==DAYS[0] else 3035
    return core, from_parts, data_by_arm, counts, crs, stat, old


def official_zip_members(url):
    ranged=ArchiveBytes(url,64 << 10)
    with ZipFile(ranged) as archive:
        only,=[m for m in archive.infolist() if m.filename.lower().endswith(".csv")]
    return ranged, only


def remote_chunks(remote, member, receipt):
    header=remote.range(member.header_offset,member.header_offset+30)
    assert header[:4]==b"PK\x03\x04" and member.compress_type==8
    name, extra=struct.unpack_from("<HH",header,26)
    start=member.header_offset+30+name+extra
    end=min(start+member.compress_size, start+CAP-remote.received)-1
    receipt["remote_range_prefix_bytes"]=remote.received
    headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
    decoder=zlib.decompressobj(-15)
    with requests.get(remote.url,headers=headers,stream=True,timeout=(12,45)) as resp:
        assert resp.status_code==206 and resp.headers["Content-Range"]==f"bytes {start}-{end}/{remote.length}"
        while True:
            block=resp.raw.read(1<<20)
            if not block:
                break
            receipt["remote_range_prefix_bytes"] += len(block)
            yield decoder.decompress(block)


def local_chunks(local, public_member, public_archive_size):
    assert local.stat().st_size==public_archive_size
    with ZipFile(local) as archive:
        entry,=[r for r in archive.infolist() if r.filename.lower().endswith(".csv")]
        assert (entry.CRC,entry.file_size,entry.compress_size)==(public_member.CRC,public_member.file_size,public_member.compress_size)
        with archive.open(entry) as f:
            while (data:=f.read(1<<22)):
                yield data


def census(day, times, bbox, local):
    date = datetime.strptime(day,"%Y%m%d")
    fmt="%H:%M:%S"
    token=date.strftime("%d/%m/%Y ").encode()
    day_unix=date.replace(tzinfo=timezone.utc).timestamp()
    readable=lambda t: datetime.fromtimestamp(t,timezone.utc).strftime(fmt).encode()
    left=readable(min(times.values())-120.)
    right=readable(max(times.values())+120.)
    stop=readable(max(times.values())+180.)
    url=f"{DMA}aisdk-{date.strftime('%Y-%m-%d')}.zip"
    remote, member=official_zip_members(url)
    if local is not None:
        assert local.name==f"aisdk-{date.strftime('%Y-%m-%d')}.zip"
    receipt=dict(source_url=url, sum_bytes_official_archive=remote.length,
                 crc32_of_public_csv=f"{member.CRC:08x}", used_matching_local_zip=local is not None)
    stream=remote_chunks(remote,member,receipt) if local is None else local_chunks(ordinary(local),member,remote.length)
    pending=b""
    indices=None
    tracks=defaultdict(lambda:defaultdict(set))
    n=0
    latest=b""
    lat_min,lon_min=bbox[1]-.2,bbox[0]-.2
    lat_max,lon_max=bbox[3]+.2,bbox[2]+.2
    try:
        for data in stream:
            rows=(pending+data).split(b"\n")
            pending=rows.pop()
            if indices is None:
                indices={x.strip().lstrip("#").strip():i for i,x in enumerate(next(csv.reader([rows.pop(0).decode("utf-8-sig")],skipinitialspace=True)))}
            for row in rows:
                if not row.startswith(token):
                    continue
                t=row[len(token):len(token)+8]
                if t < latest:
                    raise ValueError("Chronological prefix not monotonic")
                latest=t
                n+=1
                if not left <= t <= right:
                    continue
                items=next(csv.reader([row.decode("utf8",errors="replace")]))
                if len(items)!=len(indices) or items[indices["Type of mobile"]].strip() not in ("Class A","Class B"):
                    continue
                key=items[indices["MMSI"]].strip()
                role=items[indices["Ship type"]].strip()
                if not key or role not in CATEGORIES:
                    continue
                try:
                    lon=float(items[indices["Longitude"]])
                    lat=float(items[indices["Latitude"]])
                except ValueError:
                    continue
                if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
                    h,m,s=map(int,t.split(b":"))
                    tracks[key][day_unix+3600*h+60*m+s].add((lon,lat))
            if latest>=stop:
                break
    finally:
        stream.close()
    if latest<stop:
        raise ValueError(f"Limits reached at {latest!r}, before required read window")
    return tracks,dict(**receipt, decoded_elapsed_date_prefix_rows=n,last_decoded_clock_utc=latest.decode(),
        official_index_only_bytes=remote.received, added_in_memory_clipped_civilian_track_count=len(tracks))


def cohorts(tracks, times, geometry, forward, nominal, width):
    seen={k:defaultdict(dict) for k in COHORTS}
    diagnostics={}
    for g,t in times.items():
        ids=[]
        coords=[]
        statuses=Counter()
        for key,track in tracks.items():
            xy,status=track_position(track,t,width)
            statuses[status]+=1
            if xy is not None:
                ids.append(key)
                coords.append(xy)
        coords=np.asarray(coords,dtype=float).reshape(-1,2)
        geos=np.asarray(forward.transform(*coords.T)).T
        tri,distance=geometry[g].query(geos)
        parent=shapely.covers(nominal,shapely.points(coords))
        masks=(tri,distance<=60.,distance<=90.,tri & parent)
        for name,mask in zip(COHORTS,masks,strict=True):
            for i in np.flatnonzero(mask):
                seen[name][ids[i]][g]=geos[i]
        diagnostics[g]=dict(tracks_with_local_triangle=int(tri.sum()),
                            triangle_and_nominal=int((tri&parent).sum()), tracks_ambiguous=int(statuses["ambiguous"]))
    return seen, diagnostics


def brief(found, arms, cap, budget):
    out={}
    for policy, refs in found.items():
        counts={}
        for arm,data in arms.items():
            counts[arm]={str(r):one_to_one(data,refs,r) for r in (120,200,240)}
            if arm.endswith("_low"):
                assert len(data)==cap
                counts[arm]["area_budget_prefix_only"]=one_to_one(data[:budget],refs,240)
        out[policy]=dict(references=len(refs),reference_segment_pairs=sum(map(len,refs.values())),counts=counts)
    return out


def run(day,data,project,timing,local,out):
    sys.path.insert(0,str(project/"tools_local"))
    from pyproj import Transformer
    core,seg,arms,native_counts,crs,old_scope,old_scores = support_registrations(day,data,project)
    meta=data/"independent_pass_inventory"/"catalog_cache"
    _, inventory = read_inventory(meta)
    timing_info=read(timing)
    product=source_product(timing_info)
    start,_,nominal=local_product_extent(inventory)[product]
    assert start.strftime("%Y%m%d")==day and start.hour==5
    times=packet_times(timing,product,list(native_counts))
    fwd=Transformer.from_crs(4326,crs,always_xy=True)
    inverse=Transformer.from_crs(crs,4326,always_xy=True)
    ll=np.asarray(inverse.transform(*core[:,1:].T)).T
    inside=shapely.covers(nominal,shapely.points(ll))
    cover={g:int(np.sum(inside & (core[:,0]==g))) for g in native_counts}
    nominal_bounds=np.stack((ll.min(axis=0),ll.max(axis=0))).ravel()
    tracks, receipt=census(day,times,nominal_bounds,local)
    report={}
    cap=old_scope["low"]
    budget=int(old_scope["area_km2"]//1000)
    for half in (30, 60, 120):
        found, nearby=cohorts(tracks,times,seg,fwd,nominal,half)
        report[half]=dict(by_segment=nearby,matching=brief(found,arms,cap,budget))
    out.write_text(json.dumps(dict(
        date=day,raw_product=product, timing_groups_mid_utc={g:datetime.fromtimestamp(t,timezone.utc).isoformat()
                                                             for g,t in times.items()},
        source=receipt, known_old_exact_polygon_references=old_scores["reference_count"],
        known_old_exact_polygon_reference_segment_pairs=old_scores["vessel_burst_pairs"],
        support="local triangle using measured centers; original exact WKB unread",
        searched_center_count_by_segment=native_counts, searched_centers_inside_parent_nominal_by_segment=cover,
        known_old_area_km2=old_scope["area_km2"], old_nominal_alarm_limit=cap,
        area_budget_candidate_prefix=budget, new_results=report, 
        true_precision=None,true_false_alarm_density=None,formal_confirmation_scored=False),
        indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",choices=DAYS)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--timing",type=Path,required=True)
    p.add_argument("--local-ais",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    run(a.day,a.data,a.project,a.timing,a.local_ais,a.output or HERE/f"results_{a.day}.json")


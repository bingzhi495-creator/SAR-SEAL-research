"""Scan every complete row of the acquired NOAA prefix; emit no identifiers or positions."""
from collections import Counter,defaultdict
from datetime import datetime,timedelta,timezone
from hashlib import sha256
from io import BytesIO
import csv
import io
import json
import zstandard


def scan(path,common,mid,category):
    span=180
    when=datetime.fromtimestamp(mid,timezone.utc)
    lower=(when-timedelta(seconds=span)).strftime("%Y-%m-%d %H:%M:%S")
    upper=(when+timedelta(seconds=span)).strftime("%Y-%m-%d %H:%M:%S")
    west,south,east,north=common.bounds
    count=Counter();slots=defaultdict(set);tails=[];digest=sha256()
    dec=zstandard.ZstdDecompressor().decompressobj();tail=b"";ix=None
    with path.open("rb") as f:
        while block:=f.read(1<<20):
            digest.update(block)
            parts,tail=(tail+dec.decompress(block)).rsplit(b"\n",1)
            reader=csv.reader(io.StringIO(parts.decode("utf-8-sig")))
            if ix is None:
                head=next(reader)
                ix=[head.index(k) for k in ("mmsi","base_date_time","longitude","latitude","vessel_type")]
            times=[]
            for r in reader:
                assert len(r)==len(head)
                t=r[ix[1]];times.append(t)
                if t<lower or t>upper:continue
                count["matching_time_rows"]+=1
                x,y=float(r[ix[2]]),float(r[ix[3]])
                if not(west-.04<=x<=east+.04 and south-.04<=y<=north+.04):continue
                count["local_padded_rows"]+=1
                try:c=category(int(r[ix[4]]))
                except ValueError:c="unconfirmed"
                slots[r[ix[0]]].add((datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp(),x,y,c))
            count["complete_rows"]+=len(times)
            tails.append([min(times),max(times)])
    return slots,dict(acquired_and_scanned_compressed_bytes=path.stat().st_size,
        source_compressed_bytes=int((path.parent/"prefix_range.txt").read_text().split("/")[-1]),
        sha256_of_entire_scan=digest.hexdigest(),scanned_complete_rows=count["complete_rows"],matching_time_rows=count["matching_time_rows"],
        time_and_padded_bbox_rows=count["local_padded_rows"],min_utc_seen=min(t[0] for t in tails),max_utc_seen=max(t[1] for t in tails),
        final_block_earliest_utc=tails[-1][0],whole_day_checksum_validated=False,population_complete=False)

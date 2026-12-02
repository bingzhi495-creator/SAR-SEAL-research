"""Stream every official row and expose only local civil broadcasts in memory to the evaluator."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import csv
import io
import json
from unittest.mock import patch
import zstandard

from acquire import HERE, PRIVATE, AIS, intake
from complete import DAY, SIZE


def scan_for_score(path, common, mid, category):
    """Same interface as the prior prefix reader; bind evaluation to the complete day."""
    del path
    rec=json.loads((HERE/"archive.json").read_bytes())
    assert DAY.stat().st_size==rec["bytes"]==SIZE
    target=datetime.fromtimestamp(mid,timezone.utc)
    fmt="%Y-%m-%d %H:%M:%S"
    lower=(target-timedelta(seconds=180)).strftime(fmt)
    upper=(target+timedelta(seconds=180)).strftime(fmt)
    west,south,east,north=common.bounds
    dec=zstandard.ZstdDecompressor().decompressobj()
    local=defaultdict(set)
    count=Counter()
    tail=b""; fields=None; digest=sha256(); t_min="9999"; t_max=""
    with DAY.open("rb") as f:
        info=zstandard.get_frame_parameters(f.read(18))
        f.seek(0)
        for block in iter(lambda:f.read(1024**2),b""):
            digest.update(block)
            decoded=dec.decompress(block)
            count["decoded_bytes"]+=len(decoded)
            lines,tail=(tail+decoded).rsplit(b"\n",1)
            reader=csv.reader(io.StringIO(lines.decode("utf-8-sig")))
            if fields is None:
                fields=next(reader)
                k,t,x,y,cl=[fields.index(v) for v in ("mmsi","base_date_time","longitude","latitude","vessel_type")]
            for row in reader:
                assert len(row)==len(fields)
                stamp=row[t]
                t_min=min(stamp,t_min);t_max=max(stamp,t_max)
                count["scanned_complete_rows"]+=1
                if not lower<=stamp<=upper:continue
                count["matching_time_rows"]+=1
                lon,lat=float(row[x]),float(row[y])
                if not(west-.04<=lon<=east+.04 and south-.04<=lat<=north+.04):continue
                count["time_and_padded_bbox_rows"]+=1
                try:kind=category(int(row[cl]))
                except ValueError:kind="unconfirmed"
                assert row[k]
                seconds=datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
                local[row[k]].add((seconds,lon,lat,kind))
    assert digest.hexdigest()==rec["whole_sha256"]
    assert info.has_checksum and dec.eof and not dec.unused_data and not tail.strip() and count["decoded_bytes"]==info.content_size
    summary=dict(count,sha256_of_entire_scan=digest.hexdigest(),source_compressed_bytes=SIZE,
                 frame_has_checksum=True,valid_end_of_frame=True,trailing_bytes=len(tail),
                 min_utc_seen=t_min,max_utc_seen=t_max,padded_local_distinct_keys=len(local),
                 official_day_file_complete=True,complete_physical_traffic_population=None,
                 acquired_and_scanned_compressed_bytes=SIZE)
    return local,summary


def main():
    radar=json.loads((HERE/"radar.json").read_bytes())
    def write(name,values):
        assert name=="references.json"
        (HERE/"complete_references.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    with patch.object(intake,"PRIVATE",PRIVATE),patch.object(intake,"HERE",HERE),patch.object(intake,"URL",AIS), \
         patch.object(intake,"scan",scan_for_score),patch.object(intake,"dump",write):
        intake.references(radar)


if __name__=="__main__":
    main()


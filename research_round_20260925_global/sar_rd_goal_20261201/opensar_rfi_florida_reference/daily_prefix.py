"""Bounded 2 MiB replay of the official 2020 NOAA daily CSV.ZST file."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path

from shapely.geometry import Point
from shapely.ops import unary_union
import zstandard

from probe import exact_range, labels

AIS = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2020/ais-2020-12-16.csv.zst"
AIS_SIZE = 162_371_306
BLOCK = 512 * 1024
COUNT = 4
START = datetime.fromisoformat("2020-12-16T23:36:26.984")
END = datetime.fromisoformat("2020-12-16T23:36:54.886")
MID = START + (END - START) / 2
WINDOWS = {str(i):(MID-timedelta(seconds=i),MID+timedelta(seconds=i)) for i in (30,60,180)}
WINDOWS["during_slc"] = (START, END)


def run():
    _, cropped = labels("train")
    geometry = unary_union(cropped)
    xs, ys, xe, ye = geometry.bounds
    codec = zstandard.ZstdDecompressor().decompressobj()
    tag = None
    pending = b""
    header = None
    digest = sha256()
    rec = 0
    min_t, max_t, previous, backward = None,None,None,0
    table = {k:{"all":0,"invalid":0,"bounds":0,"patch_union":0} for k in WINDOWS}
    for index in range(COUNT):
        raw, proof = exact_range(AIS,index*BLOCK,(index+1)*BLOCK,AIS_SIZE,tag)
        digest.update(raw)
        tag = proof["etag"]
        whole = pending + codec.decompress(raw)
        if b"\n" not in whole:
            pending = whole
            continue
        rows, pending = whole.rsplit(b"\n",1)
        lines = csv.reader(io.StringIO(rows.decode("utf-8-sig")))
        if header is None:
            header = next(lines)
            norm = {name.replace("_", "").casefold():i for i,name in enumerate(header)}
            x = norm["longitude"] if "longitude" in norm else norm["lon"]
            y = norm["latitude"] if "latitude" in norm else norm["lat"]
            date = norm["basedatetime"]
        for row in lines:
            stamp = datetime.fromisoformat(row[date].removesuffix("Z"))
            rec += 1
            min_t = min(stamp,min_t) if min_t else stamp
            max_t = max(stamp,max_t) if max_t else stamp
            backward += int(previous is not None and stamp<previous)
            previous = stamp
            hits = [k for k,(a,b) in WINDOWS.items() if a<=stamp<=b]
            if not hits:
                continue
            invalid = False
            try:
                lon,lat = float(row[x]),float(row[y])
                invalid = not -180<=lon<=180 or not -90<=lat<=90
            except ValueError:
                invalid = True
            may = not invalid and xs<=lon<=xe and ys<=lat<=ye
            includes = may and geometry.covers(Point(lon,lat))
            for k in hits:
                table[k]["all"] += 1
                table[k]["invalid"] += int(invalid)
                table[k]["bounds"] += int(may)
                table[k]["patch_union"] += int(includes)
    return dict(source=AIS, object_size=AIS_SIZE, etag=tag, accepted_bytes=COUNT*BLOCK, prefix_sha256=digest.hexdigest(),
                decoded_rows=rec, utc_min=min_t.isoformat()+"Z", utc_max=max_t.isoformat()+"Z",
                timestamps_decreased=backward, zstd_frame_complete=codec.eof, windows=table,
                retained_individual_rows=0, complete_archive_coverage=False)


if __name__ == "__main__":
    result = run()
    with Path(__file__).with_name("daily_prefix.json").open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result),flush=True)

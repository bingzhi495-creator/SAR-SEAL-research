"""Check the published GFW model artifacts and overlap of training-chip metadata with six development scenes."""
from collections import Counter
import io
import json
from pathlib import Path
import re
import struct
import sys
import zipfile
import zlib

import numcodecs
import numpy as np
import shapely
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acquire_positive import PublicSession

GITHUB = "https://api.github.com/repos/GlobalFishingWatch/paper-industrial-activity"
REV = "c5fd585fd4fef409d17a3a60c0d923a994777975"
FIG = "https://api.figshare.com/v2/articles/"
ZARR = "detection_tiles_v4.zarr"
PATTERN = re.compile(r"(S1[AB])_IW_GRD[HF]_1S[DS][VH]_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})", re.I)
MODEL_NAME = re.compile(r"(?:\.(?:h5|hdf5|keras|onnx|pth|pt|ckpt|tflite|safetensors)|saved_model\.pb|variables\.index|\.data-\d+-of-\d+)$", re.I)


def data(session, url):
    r = session.get(url, timeout=40)
    r.raise_for_status()
    return r.json()


class Archive:
    """Access only ZIP metadata, public scene ID strings, coordinates and training partitions."""
    def __init__(self, session, url, size):
        self.session, self.url, self.size = session, url, size
        self.bytes = 0
        tail = self.range(size - 65536, size - 1)
        eocd = tail.rindex(b"PK\x05\x06")
        _, _, _, _, _, length, base, _ = struct.unpack_from("<4s4H2IH", tail, eocd)
        directory = self.range(base, size-1)
        if length > len(directory):
            raise ValueError("Incomplete directory")
        with zipfile.ZipFile(io.BytesIO(directory)) as z:
            self.members = z.infolist()
        self.base = base

    def range(self, lo, hi):
        if hi - lo > 8_000_000:
            raise ValueError("Expected small metadata segment")
        with self.session.get(self.url, headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding":"identity"},
                              timeout=40, stream=True) as r:
            if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{self.size}":
                raise IOError("Unverified anonymous byte range")
            b = r.raw.read(hi-lo+1)
        if len(b) != hi-lo+1:
            raise IOError("Truncated byte range")
        self.bytes += len(b)
        return b

    def array(self, key):
        allowed = {"detect_id","detect_lat","detect_lon"}
        prefix = ZARR + ("/"+key if key in allowed else ".index/"+key)
        if key not in allowed and key not in {"train/all/train", "train/0/train", "train/0/validation"}:
            raise ValueError("Not an admitted metadata partition")
        group = [m for m in self.members if m.filename.rsplit("/",1)[0] == prefix and not m.is_dir()]
        lo = min(m.header_offset + self.base for m in group)
        hi = max(m.header_offset + self.base + 30 + len(m.filename.encode()) + m.compress_size + 256 for m in group)
        packed = self.range(lo, hi)
        chunks = {}
        for m in group:
            at = m.header_offset + self.base - lo
            if packed[at:at+4] != b"PK\x03\x04":
                raise ValueError("Missing archive file header")
            ns, ne = struct.unpack_from("<HH", packed, at+26)
            start = at+30+ns+ne
            buf = packed[start:start+m.compress_size]
            if m.compress_type == zipfile.ZIP_DEFLATED:
                buf = zlib.decompress(buf, -15)
            elif m.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Unsupported outer compression")
            if zlib.crc32(buf) != m.CRC:
                raise ValueError("Archive CRC mismatch")
            name = m.filename.rsplit("/",1)[1]
            if name == ".zarray":
                attrs = json.loads(buf)
            elif name.isdigit():
                chunks[int(name)] = buf
        codec = numcodecs.get_codec(attrs["compressor"])
        filt = (numcodecs.get_codec(attrs["filters"][0]) if attrs["filters"] else None)
        arrays = []
        for k in range(len(chunks)):
            b = codec.decode(chunks[k])
            arrays.append(filt.decode(b) if filt else np.frombuffer(b,dtype=attrs["dtype"]))
        return np.concatenate(arrays)[:attrs["shape"][0]]


def domain():
    def read(path):
        return {f["properties"]["product"]: shape(f["geometry"]) for f in json.loads(path.read_text())["features"]}
    areas = read(ROOT / "engineering_local/val_searchable_water.geojson")
    extra = ROOT / "third_development_footprint"
    for rec in json.loads((extra / "expanded_admission.json").read_text())["products"]:
        areas.update(read(extra / rec["folder"] / "private/water_ne.geojson"))
    if len(areas) != 6:
        raise ValueError("Expected six unique development water footprints")
    return areas


def overlap(ids, lat, lon, split, areas):
    ids, lat, lon = ids[split], lat[split], lon[split]
    parsed = [PATTERN.search(str(s)) for s in ids]
    dates = [m.group(2)[:8] if m else "" for m in parsed]
    timed = [d for d in dates if d]
    report = {}
    for scene, geom in sorted(areas.items()):
        satellite, _, _, _, _, start, end, orbit, take, _ = scene.split("_")
        coverage = shapely.intersects_xy(geom, lon, lat)
        match = np.array([bool(m and m.group(1) == satellite and m.group(4) == orbit and m.group(5) == take
                               and m.group(2) <= end and m.group(3) >= start) for m in parsed])
        same_day = np.array([date == start[:8] for date in dates])
        report[scene] = dict(same_satellite_orbit_datatake_overlapping_utc=int(match.sum()),
                             same_archive_pass_and_inside_water=int(np.sum(coverage & match)),
                             same_utc_day_and_inside_water=int(np.sum(coverage & same_day)),
                             any_date_inside_water=int(coverage.sum()),
                             within_water_earlier_date=int(np.sum(coverage & np.array([bool(d) and d < start[:8] for d in dates]))),
                             within_water_later_date=int(np.sum(coverage & np.array([d > start[:8] for d in dates]))))
    return dict(records=len(ids), parsed_dates=len(timed), earliest_utc_day=min(timed,default=None),
                latest_utc_day=max(timed,default=None), per_year=dict(Counter(d[:4] for d in timed)), scenes=report)


def main():
    areas = domain()
    with PublicSession() as session:
        tree = data(session, f"{GITHUB}/git/trees/{REV}?recursive=1")
        if tree["truncated"]:
            raise ValueError("Incomplete publication manifest")
        releases = data(session,GITHUB+"/releases?per_page=100")
        record = data(session,FIG+"24309469/versions/3")
        analysis = data(session,FIG+"24309475/versions/4")
        def file_list(d):
            return [{"name":f["name"],"bytes":f["size"],"id":f["id"]} for f in d["files"]]
        f, = [v for v in record["files"] if v["name"]=="detection_tiles.zip"]
        src = Archive(session, f["download_url"], f["size"])
        ids, lat, lon = [src.array(k) for k in ("detect_id","detect_lat","detect_lon")]
        indices = {k:src.array(k).astype(int) for k in ("train/all/train","train/0/train","train/0/validation")}
        if len(ids) != 11965 or any(len(set(ix)) != len(ix) or np.any(ix < 0) or np.any(ix >= len(ids)) for ix in indices.values()):
            raise ValueError("Unexpected published data/split shape")
        fold_train = set(indices["train/0/train"])
        fold_val = set(indices["train/0/validation"])
        if fold_train & fold_val or fold_train | fold_val != set(indices["train/all/train"]):
            raise ValueError("Fold 0 does not partition the full training pool")
        splits = {k:overlap(ids,lat,lon,ix,areas) for k,ix in indices.items()}
        detector_files = [v["path"] for v in tree["tree"] if v["type"]=="blob" and MODEL_NAME.search(v["path"])]
        raw = f"https://raw.githubusercontent.com/GlobalFishingWatch/paper-industrial-activity/{REV}/"
        scope = {}
        for name, required in {"detector/core/detector.py":"backscatter.select(\"VH\").gte(",
            "nnets/vessels/model.py":"GlobalAveragePooling2D()", "nnets/vessels/README.md":"length regression",
            "LICENSE":"Noncommercial Use Only"}.items():
            r = session.get(raw+name,timeout=30)
            r.raise_for_status()
            if required not in r.text:
                raise ValueError(f"Changed source contract: {name}")
            scope[name]=r.status_code
    out = dict(checked="2026-12-01", repo_revision=REV, github_tree_http=200, checked_source_http=scope,
               tracked_files=sum(r["type"]=="blob" for r in tree["tree"]), release_count=len(releases),
               tracked_checkpoint_name_hits=detector_files, training_archive_files=file_list(record),
               training_figshare_license=record["license"], analysis_figshare_license=analysis["license"],
               analysis_file_count=len(analysis["files"]), analysis_checkpoint_name_hits=[x["name"] for x in analysis["files"] if MODEL_NAME.search(x["name"])],
               detection_zip_entries=len(src.members), detection_zip_checkpoint_hits=[m.filename for m in src.members if MODEL_NAME.search(m.filename)],
               anonymous_metadata_range_status=206, detection_zip_bytes=f["size"], total_bytes_read=src.bytes,
               index_based_overlap=splits, admitted_dense_checkpoints=0,
               interpretation="Published CFAR localization and candidate classification/length head. No inference on study scenes.")
    Path(__file__).with_name("audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

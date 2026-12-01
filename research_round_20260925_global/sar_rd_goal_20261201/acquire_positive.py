"""Fetch public, eligible OpenSAR Insight RC/XML examples from pinned tar.zst archives."""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time
import tempfile
from xml.etree import ElementTree as ET

import numpy as np
import requests
import zstandard

REVISION = "e90a0c0465cfb8484b4f356ef968d976054f453a"
BASE = f"https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/{REVISION}"
CHUNK = 32 * 1024 * 1024


class PublicSession(requests.Session):
    """Use the host network configuration for anonymous public reads."""
    def __init__(self):
        super().__init__()
        self.auth = lambda request: request

    def rebuild_auth(self, request, response):
        request.headers.pop("Authorization", None)


def write_atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
        except OSError:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class CachedStream:
    """Replay an immutable prefix on restart and append validated HTTP ranges."""
    def __init__(self, split, root, kind, session, prefetch=0):
        self.root = root / "range_cache" / split / kind
        self.root.mkdir(parents=True, exist_ok=True)
        self.url = f"{BASE}/{split}/{split}_{kind}.tar.zst"
        self.session = session
        self.length = None
        self.offset = 0
        self.cache_index = -1
        self.data = b""
        self.split = split
        self.prefetch = prefetch
        self.pool = concurrent.futures.ThreadPoolExecutor(prefetch) if prefetch else None
        self.future = {}

    def fetch(self, start, dest):
        for attempt in range(5):
            try:
                end = start + CHUNK - 1
                with self.session.get(self.url, params={"public_range": start}, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, timeout=(12, 50), stream=True) as resp:
                    resp.raise_for_status()
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
                    if resp.status_code != 206 or not match:
                        raise ValueError("Unverified byte range")
                    lo, hi, total = map(int, match.groups())
                    if lo != start or hi != min(end, total - 1):
                        raise ValueError("Unexpected HTTP range")
                    data = resp.content
                    if len(data) != hi-lo+1:
                        raise ValueError("Incomplete HTTP range")
                    write_atomic(dest, data)
                    if not (self.root / "length.txt").exists():
                        write_atomic(self.root / "length.txt", str(total).encode())
                    print(self.split, dest.name, hi+1, "bytes cached", flush=True)
                    return
            except (requests.RequestException, OSError, ValueError) as error:
                print(self.split, "retry", attempt+1, type(error).__name__, flush=True)
                if attempt == 4:
                    raise RuntimeError(f"Range {start} failed") from None
                time.sleep(attempt + 1)

    def schedule_next(self, index):
        if not self.pool:
            return
        for next_idx in range(index + 1, index + 1 + self.prefetch):
            path = self.root / f"{next_idx:05d}.bin"
            if next_idx * CHUNK < self.length and next_idx not in self.future and not path.exists():
                self.future[next_idx] = self.pool.submit(self.fetch, next_idx * CHUNK, path)

    def read(self, size):
        if not size or (self.length is not None and self.offset >= self.length):
            return b""
        index, within = divmod(self.offset, CHUNK)
        if self.cache_index != index:
            dest = self.root / f"{index:05d}.bin"
            pending = self.future.pop(index, None)
            if pending is not None:
                pending.result()
            if not dest.is_file() or not (self.root / "length.txt").is_file():
                self.fetch(index*CHUNK, dest)
            self.length = int((self.root / "length.txt").read_text())
            self.schedule_next(index)
            self.data = dest.read_bytes()
            if len(self.data) != min(CHUNK, self.length-index*CHUNK):
                raise ValueError("Incomplete cached range")
            self.cache_index = index
        part = self.data[within:within+size]
        self.offset += len(part)
        return part


def annotations(tf, vessel_flag="true", label_directory=None):
    eligible = {}
    acquisition_map = {}
    if label_directory is not None:
        label_directory.mkdir(parents=True, exist_ok=True)
    for member in tf:
        if not member.isfile() or member.size > 1_000_000:
            continue
        name = Path(member.name).name
        m = re.fullmatch(r"DB_OPENSAR_VD_(\d+)\.xml", name)
        if not m:
            continue
        data = tf.extractfile(member).read()
        root = ET.fromstring(data)
        scene = root.findtext("SARData/SARProduct")
        if label_directory is not None:
            if not scene or m[1] in acquisition_map:
                raise ValueError("Missing acquisition or repeated source patch in XML archive")
            acquisition_map[m[1]] = scene
            write_atomic(label_directory / name, data)
        boxes = []
        for ship in root.findall(".//List_of_ships/Ship"):
            if ship.findtext("Confidence","").strip().upper() != "HIGH" or ship.findtext("Is_Vessel","").strip().lower() != vessel_flag:
                continue
            b = ship.find("BoundingBox_RC_Local")
            if b is not None:
                try:
                    box = [int(b.findtext(key)) for key in ("Top","Left","Bottom","Right")]
                except (ValueError,TypeError):
                    continue
                if 0 <= box[0] < box[2] and 0 <= box[1] < box[3]:
                    boxes.append(box)
        if boxes:
            eligible[m[1]] = (name, data, boxes, scene)
    if label_directory is not None:
        mapping = {"publication_revision": REVISION, "id_to_sar_product": acquisition_map}
        write_atomic(label_directory / "patch_to_acquisition.json", (json.dumps(mapping, indent=2, sort_keys=True) + "\n").encode())
    return eligible


def process(split, dest, requested, min_scenes, prefetch, cache_root=None, kind="range_compressed_rescaled", all_labels=False):
    accepted, examined, rejected = {}, 0, 0
    output = dest / split
    output.mkdir(parents=True,exist_ok=True)
    with PublicSession() as s:
        reader=CachedStream(split,cache_root or dest,"labels",s)
        with zstandard.ZstdDecompressor().stream_reader(reader,closefd=False) as decoded, tarfile.open(fileobj=decoded,mode="r|") as tf:
            label_directory = (cache_root or dest) / "full_labels" / split if all_labels else None
            labels=annotations(tf, label_directory=label_directory)
        print(split,"eligible",len(labels),flush=True)
        reader=CachedStream(split,cache_root or dest,kind,s,prefetch)
        def progress():
            status = {"split":split,"official_revision":REVISION,"eligible_xml":len(labels),"examined_arrays":examined,"invalid_matched_arrays":rejected,
                      "prefix_bytes_consumed":reader.offset,"accepted":list(accepted.values())}
            write_atomic(dest / f"{split}_admission.json", (json.dumps(status,indent=2)+"\n").encode())
        with zstandard.ZstdDecompressor().stream_reader(reader,closefd=False) as decoded, tarfile.open(fileobj=decoded,mode="r|") as tf:
            for obj in tf:
                if not obj.isfile():
                    continue
                name=Path(obj.name).name
                m=re.search(r"-VD_(\d+)_rescaled\.npy$",name)
                if not m or "-vh-" not in name:
                    continue
                examined+=1
                idx=m[1]
                if idx in accepted or idx not in labels or obj.size>16_000_000:
                    continue
                xmlname,xml,boxes,scene=labels[idx]
                data=tf.extractfile(obj).read()
                arr=np.load(io.BytesIO(data),allow_pickle=False)
                if arr.ndim!=2 or not np.iscomplexobj(arr) or not np.isfinite(arr).all():
                    rejected+=1
                    continue
                boxes_in=[b for b in boxes if b[2]<=arr.shape[0] and b[3]<=arr.shape[1]]
                if not boxes_in:
                    rejected+=1
                    continue
                for path, content in ((output / name, data), (output / xmlname, xml)):
                    if not path.is_file() or path.read_bytes() != content:
                        write_atomic(path, content)
                accepted[idx]={"id":int(idx),"scene":scene,"shape":list(arr.shape),"dtype":str(arr.dtype),"rc_sha256":hashlib.sha256(data).hexdigest(),
                               "xml_sha256":hashlib.sha256(xml).hexdigest(),"high_in_bounds":len(boxes_in)}
                progress()
                scenes={x["scene"] for x in accepted.values()}
                print(split,"positive",idx,"count",len(accepted),"scenes",len(scenes),flush=True)
                if len(accepted)>=requested and len(scenes)>=min_scenes:
                    break
        progress()
        if reader.pool:
            reader.pool.shutdown(wait=True, cancel_futures=True)
        return split,len(accepted)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--requested",type=int,default=12)
    cli.add_argument("--min-scenes",type=int,default=1)
    cli.add_argument("--prefetch",type=int,default=0)
    cli.add_argument("--cache-root",type=Path,default=None)
    cli.add_argument("--all-labels", action="store_true", help="Restore all original XMLs and patch-to-acquisition mapping for chart-level evaluation in the local cache")
    cli.add_argument("--splits",nargs="+",choices=("train","val","test"),default=["train","val","test"])
    args=cli.parse_args()
    with concurrent.futures.ThreadPoolExecutor(len(args.splits)) as pool:
        futures=[pool.submit(process,s,args.out,args.requested,args.min_scenes,args.prefetch,args.cache_root,all_labels=args.all_labels) for s in args.splits]
        for f in concurrent.futures.as_completed(futures):
            print("complete",f.result(),flush=True)

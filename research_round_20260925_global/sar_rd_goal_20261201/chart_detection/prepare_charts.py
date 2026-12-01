"""Prepare compact local RD feature maps from every published VH array in a split."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.fft import fft, fftshift
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weak_ranking"))
from scan_publisher_nonship import Snapshot
from source_roles import read_roles, source_object, shore_bin


def features(rc):
    if rc.ndim != 2 or rc.shape[1] != 512 or not np.iscomplexobj(rc) or not np.isfinite(rc).all():
        raise ValueError("Expected complex, finite full-width VH patch")
    # Origin of each row is raw slow time 16*j. Distance cell centers are 4*k+2.
    padded = np.pad(rc.astype(np.complex64, copy=False), ((32, 31), (0, 0)), mode="constant")
    samples = np.lib.stride_tricks.sliding_window_view(padded,64,axis=0)[::16]
    tapered = samples*np.hanning(64).astype(np.float32)
    coeff = fftshift(fft(tapered,axis=-1,norm="ortho"),axes=-1)
    pwr = np.abs(coeff)**2
    total = pwr.mean(axis=-1).reshape(len(pwr),128,4)
    band = pwr.reshape(len(pwr),128,4,8,8).mean(axis=(2,4)).transpose(2,0,1)
    values = np.concatenate([total.mean(axis=2)[None],total.max(axis=2)[None],band],axis=0)
    reference = max(float(np.median(values[0])),1e-18)
    db = 10*np.log10(np.maximum(values/reference,1e-6))
    return np.clip(db / 12, -4, 5).astype(np.float16)


def read_labels(reader, roles):
    labels = {}
    with zstandard.ZstdDecompressor().stream_reader(reader,closefd=False) as decomp:
        with tarfile.open(fileobj=decomp,mode="r|") as tar:
            for member in tar:
                m = re.fullmatch(r"DB_OPENSAR_VD_(\d+)\.xml",Path(member.name).name)
                if not m or not member.isfile():
                    continue
                xml = ET.fromstring(tar.extractfile(member).read())
                scene = xml.findtext("SARData/SARProduct")
                swath = xml.findtext("SARData/SLCSwath")
                objs = []
                for obj in xml.findall(".//List_of_ships/Ship"):
                    ref = source_object(obj,scene,swath,roles)
                    if ref is None:
                        raise ValueError("Incomplete upstream object join")
                    rect = obj.find("BoundingBox_RC_Local")
                    bounds = [int(rect.findtext(k)) for k in ("Top","Bottom","Left","Right")] if rect is not None else None
                    objs.append({"id":ref["detect_id"],"is_vessel":ref["is_vessel"],"confidence":ref["confidence"],
                                 "shore":shore_bin(ref),"box":bounds})
                labels[int(m[1])]={"scene":scene,"objects":objs}
    return labels


class FollowingSnapshot(Snapshot):
    """Wait for the active acquisition worker to finish local, atomic chunks."""
    def read(self, n):
        if self.offset >= self.limit and self.limit < self.total:
            deadline = time.monotonic() + 180
            while self.limit < self.total:
                idx = self.limit // (32 * 1024 * 1024)
                expected = min(32 * 1024 * 1024, self.total-self.limit)
                part = self.root / f"{idx:05d}.bin"
                if part.is_file() and part.stat().st_size == expected:
                    self.limit += expected
                    continue
                if self.offset < self.limit:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Waiting for the next completed public archive chunk")
                time.sleep(2)
        return super().read(n)


def prepare(args):
    root = args.intake/"range_cache"/args.split
    dest = args.output / args.split
    dest.mkdir(parents=True,exist_ok=True)
    labels = read_labels(Snapshot(root/"labels"),read_roles(args.roles))
    expected = {"train":2671,"val":311}[args.split]
    if len(labels)!=expected:
        raise ValueError("Incomplete label archive")
    records = {}
    reader = FollowingSnapshot(root/"range_compressed_rescaled")
    with zstandard.ZstdDecompressor().stream_reader(reader,closefd=False) as decomp:
        with tarfile.open(fileobj=decomp,mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                match = re.fullmatch(r"s1[a-z]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(member.name).name)
                if not match:
                    continue
                idx=int(match[1])
                if idx not in labels or idx in records:
                    raise ValueError("Wrong VH membership")
                rc = np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False)
                records[idx] = {"patch":idx,"native_shape":list(rc.shape),**labels[idx]}
                path = dest / f"{idx}.npy"
                if not path.is_file():
                    maps = features(rc)
                    tmp = dest / f"{idx}.new.npy"
                    np.save(tmp,maps,allow_pickle=False)
                    tmp.replace(path)
                if len(records)%350==0:
                    print(args.split,len(records),flush=True)
                if len(records)==expected:
                    break
    if set(records)!=set(labels):
        raise ValueError(f"Need remaining public VH stream: {len(records)}/{len(labels)}")
    (dest/"index_private.json").write_text(json.dumps(list(records.values())),encoding="utf8")
    print("Complete",args.split,len(records),len({r["scene"] for r in records.values()}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("intake",type=Path)
    p.add_argument("roles",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("split",choices=["train","val"])
    prepare(p.parse_args())

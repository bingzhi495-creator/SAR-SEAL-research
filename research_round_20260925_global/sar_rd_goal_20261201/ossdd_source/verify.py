"""Read original TIFF strips independently and recheck rank, crop, label margin, and splits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from archive import HERE, index
from sample import anchors


def raw_strip(data):
    if data[:4] != b"II*\x00":
        raise ValueError("Expected a little-endian classic TIFF")
    off=struct.unpack_from("<I",data,4)[0]
    entries=struct.unpack_from("<H",data,off)[0]
    tags={}
    for i in range(entries):
        pos=off+2+12*i
        tag,kind,n=struct.unpack_from("<HHI",data,pos)
        if n==1 and kind in (3,4):
            tags[tag]=struct.unpack_from("<H" if kind==3 else "<I",data,pos+8)[0]
    required={256:700,257:700,258:32,259:1,277:1,278:700,279:1960000,339:3}
    if any(tags.get(k)!=v for k,v in required.items()) or tags.get(274,1)!=1:
        raise ValueError("Unsupported geometry, compression, or sample type")
    return np.frombuffer(data,dtype="<f4",count=700*700,offset=tags[273]).reshape(700,700)


def check(args):
    with (args.cache/"metadata.csv").open(encoding="utf-8-sig") as f:
        table={x["file_name"][:-4]:x for x in csv.DictReader(f)}
    original=index(args.cache)
    with np.load(args.cache.parent/"source.npz", allow_pickle=False) as data:
        groups=data["acquisitions"]
        tiles=data["tile_ids"]
        labels=data["labels"]
        dates=data["dates"]
        splits=data["split"]
        assert data["images"].shape==data["images_vv"].shape==(len(tiles),1,32,32)
        assert set(dates[splits=="train"]).isdisjoint(dates[splits=="holdout"])
        assert set(groups[splits=="train"]).isdisjoint(groups[splits=="holdout"])
        assert set(tiles[splits=="train"]).isdisjoint(tiles[splits=="holdout"])
        assert all(table[k]["split"]=="train" and float(table[k]["land_fraction"])==0 for k in tiles)
        errors=[]
        windows=0
        for acq in np.unique(groups):
            eligible=sorted(set(tiles[groups==acq]),key=lambda v:hashlib.sha256(("QA|"+v).encode()).digest())
            for tile in eligible[:2]:
                indices=np.flatnonzero(tiles==tile)
                a=(args.cache/"Metadata_aabb"/f"Metadata_aabb_{tile}.txt").read_bytes()
                pos=anchors(tile,a)
                boxes=[list(map(int,line.split()[1:5])) for line in a.splitlines()[1:] if line.strip()]
                for i,(x,y,lab) in zip(indices,pos,strict=True):
                    assert labels[i]==lab
                    if not lab:
                        for x1,y1,x2,y2 in boxes:
                            assert max(x1-x,x-x2,y1-y,y-y2)>64
                for pol,key in (("VH","images"),("VV","images_vv")):
                    name=f"Chip_{pol}/Chip_{pol}_{tile}.tif"
                    b=(args.cache/name).read_bytes()
                    assert zlib.crc32(b)==original[name].CRC
                    im=raw_strip(b)
                    for i,(x,y,_) in zip(indices,pos,strict=True):
                        raw=im[y-32:y+32,x-32:x+32].astype(np.float64)
                        q=np.maximum(raw,0)**2
                        mean=(q[::2,::2]+q[1::2,::2]+q[::2,1::2]+q[1::2,1::2])/4
                        ordered=np.sort(mean,axis=None)
                        rank=(np.searchsorted(ordered,mean,"left")+np.searchsorted(ordered,mean,"right")-1)/2046
                        errors.append(float(np.max(np.abs(rank-data[key][i,0]))))
                        windows+=1
        assert max(errors)<1e-7
        result=dict(independently_checked_groups=len(np.unique(groups)), dual_channel_window_checks=windows,
                    max_rank_difference=max(errors), independent_tiff_reader="direct uncompressed IEEE float32 TIFF strip",
                    source_dates_disjoint=True, source_prefixes_disjoint=True, source_tiles_disjoint=True,
                    all_tiles_author_train_and_zero_land_fraction=True)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    check(parser.parse_args())

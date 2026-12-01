"""Recover only the already admitted VH chips missing from direct local copies."""
import io
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
import zstandard
from admit import CACHE, ROOT
sys.path.insert(0, str(ROOT))
from scan_publisher_nonship import Snapshot


def main():
    missing=set(json.loads((CACHE/'missing_keys.json').read_text()))
    if not missing:return
    snapshot=Snapshot(ROOT/'intake_local/range_cache/train/range_compressed_rescaled')
    assert snapshot.limit==snapshot.total
    target=CACHE/'native';target.mkdir(exist_ok=True)
    with zstandard.ZstdDecompressor().stream_reader(snapshot,closefd=False) as stream:
        with tarfile.open(fileobj=stream,mode='r|',bufsize=2**20) as archive:
            for member in archive:
                name=Path(member.name).name
                key=re.fullmatch(r's1[a-z]-iw-raw-s-vh-.+-VD_(\d+)_rescaled.npy',name)
                if not key or key[1] not in missing or not member.isfile():continue
                raw=archive.extractfile(member).read();data=np.load(io.BytesIO(raw),allow_pickle=False)
                assert data.ndim==2 and data.shape[1]==512 and np.iscomplexobj(data) and np.isfinite(data).all()
                temp=target/(name+'.part');temp.write_bytes(raw);temp.replace(target/name);missing.remove(key[1])
                if not missing:break
    assert not missing


if __name__=='__main__':main()

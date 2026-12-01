"""Compare the chosen inputs with exact-named ordinary public train archive members."""
import argparse
from collections import Counter
from pathlib import Path
import io
import sys
import tarfile
import numpy as np
from provenance_io import HERE,ROOT,DAYS,read,put,observed,polar_cache
sys.path.insert(0,str(ROOT/"tools_local"));sys.path.insert(0,str(ROOT))
from scan_publisher_nonship import Snapshot
import zstandard


def run(data):
    local=data/HERE.name
    expect={}
    for d in DAYS:
        for k in read(local/f"{d}_sample.json"):
            vh,=list((observed(d)/"native").glob(f"*-s-vh-*-VD_{k}_rescaled.npy"))
            for pol in ("vh","vv"):
                expect[vh.name.replace("-s-vh-",f"-s-{pol}-")]=(d,k,pol,vh if pol=="vh" else polar_cache(d)/"native_vv"/f"{k}.npy")
    arc=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
    assert arc.limit==arc.total
    seen=set();totals=Counter();prior=Counter();dtypes=set()
    with zstandard.ZstdDecompressor().stream_reader(arc,closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as tf:
        for item in tf:
            name=Path(item.name).name
            if name not in expect or not item.isfile():continue
            assert name not in seen and 0<item.size<16_000_000
            d,k,pol,old=expect[name]
            byte_payload=tf.extractfile(item).read()
            a=np.load(io.BytesIO(byte_payload),allow_pickle=False)
            assert np.iscomplexobj(a) and a.ndim==2 and a.shape[1]==512 and np.isfinite(a).all()
            if old.is_file():
                assert np.array_equal(a,np.load(old,allow_pickle=False))
                prior[d+"/"+pol]+=1
            dest=local/d
            dest.mkdir(exist_ok=True,parents=True)
            (dest/f"{pol}_{k}.npy").write_bytes(byte_payload)
            seen.add(name);totals[d+"/"+pol]+=1;dtypes.add(str(a.dtype))
            if len(seen)==len(expect):break
    assert seen==set(expect)
    put(HERE/"archive_check.json",dict(members_per_date_and_channel=totals,prior_native_copies_array_equal=prior,
        official_train_revision="e90a0c0465cfb8484b4f356ef968d976054f453a",archive_member_array_types=sorted(dtypes),
        complete_archive_size_bytes=arc.total,all_selected_arrays_finite=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)

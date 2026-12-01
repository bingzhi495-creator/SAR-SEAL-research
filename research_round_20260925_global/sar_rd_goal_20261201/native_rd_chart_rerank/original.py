"""Resolve empty or altered local copies against the complete publisher training archive before calibration."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import argparse
import re
import sys
import tarfile
import numpy as np
from chart_scores import HERE,DAYS,folder,write


def main(project,data,cache):
    import torch
    import zstandard
    sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(project)]
    from fit import Net,SEEDS
    from prepare import rd_view
    from scan_publisher_nonship import Snapshot
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    day_chart={};local={};tables={};stats={day:Counter() for day in DAYS}
    for day in DAYS:
        src=folder(project,day)/"native"
        local[day]={int(p.name.split("-VD_")[1].split("_")[0]):p for p in src.glob("*-vh-*-VD_*_rescaled.npy")}
        with np.load(cache/f"{day}_chart.npz",allow_pickle=False) as z:tables[day]={k:z[k] for k in z.files}
        for i,ident in enumerate(tables[day]["ids"]):
            assert ident not in day_chart
            day_chart[ident]=(day,i)
    snap=Snapshot(project/"intake_local/range_cache/train/range_compressed_rescaled")
    assert snap.limit==snap.total
    visited=set()
    changed_views={day:[] for day in DAYS}
    with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as archive:
        for member in archive:
            m=re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(member.name).name)
            if not m or int(m[1]) not in day_chart:continue
            k=int(m[1])
            assert k not in visited
            visited.add(k)
            day,i=day_chart[k]
            count=stats[day]
            official=np.load(BytesIO(archive.extractfile(member).read()),allow_pickle=False)
            ordinary=np.load(local[day][k],mmap_mode="r",allow_pickle=False)
            assert official.shape==ordinary.shape and official.dtype==ordinary.dtype==np.complex64
            same=np.array_equal(official,ordinary,equal_nan=True)
            count["archive_members_compared"]+=1
            count["exact_array_agreement"]+=int(same)
            good=bool(np.isfinite(official).all() and np.any(official))
            count["archive_valid_finite_nonempty"]+=int(good)
            count["archive_all_zero"]+=int(not np.any(official))
            count["archive_nonfinite"]+=int(not np.isfinite(official).all())
            if not same:
                old=bool(tables[day]["valid"][i])
                count["changed_local_validity"]+=int(good!=old)
                tables[day]["valid"][i]=good
                tables[day]["seed_probability"][i]=np.nan
                if good:
                    view=rd_view(official)
                    assert view is not None
                    changed_views[day].append((i,view[0]))
            if len(visited)==len(day_chart):break
    assert len(visited)==len(day_chart)
    nets=[]
    for seed in SEEDS:
        net=Net()
        net.load_state_dict(torch.load(data/"native_rd_bag_sar_transfer/derived"/f"expanded_{seed}.pt",
                                       map_location="cpu",weights_only=True))
        nets.append(net.eval())
    for day in DAYS:
        changes=changed_views[day]
        if changes:
            idx=np.array([i for i,_ in changes])
            inp=torch.from_numpy(np.stack([a for _,a in changes])[:,None])
            with torch.inference_mode():
                for j,net in enumerate(nets):
                    tables[day]["seed_probability"][idx,j]=torch.cat([net(x).sigmoid() for x in inp.split(64)]).numpy()
        np.savez(cache/f"{day}_verified_chart.npz",**tables[day])
        assert np.isfinite(tables[day]["seed_probability"]).all(1).sum()==stats[day]["archive_valid_finite_nonempty"]
    write(HERE/"publisher_check.json",dict(member_counts=stats,full_training_archive_bytes=snap.total,
                                          declared_members=len(day_chart),verified_members=len(visited)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["project","data","cache"]:p.add_argument("--"+arg,required=True,type=Path)
    main(**vars(p.parse_args()))

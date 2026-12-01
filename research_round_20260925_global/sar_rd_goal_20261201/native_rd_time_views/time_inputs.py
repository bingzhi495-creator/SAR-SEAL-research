"""Construct four non-overlapping native Doppler x range power views from published complex VH."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import hashlib
from io import BytesIO
from itertools import permutations
from pathlib import Path
import os
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from scipy.fft import fft,fftshift
import zstandard

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path[:0]=[str(HERE.parent/"native_rd_crop_classification"),str(HERE.parent/"native_rd_focus_transfer"),
              str(ROOT),str(ROOT/"tools_local")]
from prepare import rd_view
from focus_inputs import put, read
from scan_publisher_nonship import Snapshot
from rc_geolocation import ChipGeometry,_annotation


def image(power,avg):
    return (np.clip(10*np.log10(np.maximum(power/avg,1e-12)),-24,24)/24).astype("f4")


def views(raw):
    n,width=raw.shape
    assert width==512 and raw.dtype==np.complex64 and np.isfinite(raw).all()
    boundaries=np.arange(5)*n//4
    lengths=np.diff(boundaries)
    assert lengths.sum()==n and lengths.max()-lengths.min()<=1 and 64<=lengths.min()<=lengths.max()<=256
    values=[];dft=0.;eng=0.;independent=0.
    for a,b in zip(boundaries,boundaries[1:]):
        x=raw[a:b].astype("c16");h=len(x)
        spec=fftshift(fft(x,n=256,axis=0),axes=0)/np.sqrt(h)
        power=np.abs(spec)**2
        mean=np.square(np.abs(x)).mean(0)
        error=np.linalg.norm(power.mean(0)-mean)/np.linalg.norm(mean)
        eng=max(eng,error)
        j,c=81,205
        freq=(j-128)/256
        direct=np.dot(np.exp(-2j*np.pi*freq*np.arange(h)),x[:,c])/np.sqrt(h)
        dft=max(dft,abs(direct-spec[j,c])/max(np.linalg.norm(x[:,c]),1e-30))
        grid=power.reshape(64,4,64,8).mean((1,3))
        scalar=power[4*17:4*18,8*28:8*29].sum()/32
        independent=max(independent,abs(scalar-grid[17,28])/max(grid.max(),1e-30))
        values.append(grid)
    p=np.stack(values); avg=float(p.mean())
    assert avg>0 and eng<1.e-11 and dft<1.e-12 and independent<1.e-12
    return image(p,avg),image(p.mean(0),avg),lengths,eng,dft,independent


def main(data):
    cache=data/HERE.name;cache.mkdir(exist_ok=True,parents=True)
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        key,day,sw,old=(z[k] for k in ("key","day","swath","x"))
    idx={k:i for i,k in enumerate(key)}
    assert len(key)==531 and len(set(key))==531
    roster=read(ROOT/"intake_local/full_labels/train/patch_to_acquisition.json")["id_to_sar_product"]
    shapes={str(r["patch"]):tuple(r["native_shape"]) for r in read(ROOT/"chart_detection/charts_private/train/index_private.json")}
    arc=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
    assert arc.limit==arc.total==10395354466
    ordered=np.zeros((len(key),4,64,64),"f4");av=np.zeros((len(key),64,64),"f4")
    perm=np.zeros((len(key),4),int)
    allperm=list(permutations(range(4)))
    seed=b"native-rd-quarter-order-v1:"
    seen=set();audit=defaultdict(list);ctrl=Counter();cross=np.zeros((4,4),int)
    errors=np.zeros(4)
    pat=re.compile(r"(s1[ab])-iw-raw-s-vh-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d+)-([0-9a-f]+)-iw([123])-VD_(\d+)_rescaled\.npy",re.I)
    with zstandard.ZstdDecompressor().stream_reader(arc,closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as tf:
        for member in tf:
            hit=pat.fullmatch(Path(member.name).name)
            if not hit or hit[7] not in idx:continue
            k=hit[7];i=idx[k]
            assert member.isfile() and k not in seen and member.size<16000000
            raw=np.load(BytesIO(tf.extractfile(member).read()),allow_pickle=False)
            assert raw.shape==shapes[k]
            xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
            parent=xml.findtext("SARData/SARProduct")
            mission,_,_,_,_,t0,t1,orbit,take,_=parent.lower().split("_")
            assert roster[k]==parent and day[i]==hit[2][:8]
            assert (hit[1].lower(),hit[4],hit[5].lower(),hit[6])==(mission,orbit,take,sw[i])
            assert max(t0,hit[2].lower())<min(t1,hit[3].lower())
            geom=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",raw.shape)
            obj,=xml.findall(".//List_of_ships/Ship/Centroid_Position")
            rr,cc=(float(obj.findtext(v))-1 for v in ("Scene_Line","Scene_Sample"))
            assert geom.valid(geom.pulse(rr),cc)
            prf=float(_annotation(geom.safe_path).findtext(".//prf"))
            old_view=rd_view(raw)
            assert old_view is not None
            e0=float(np.abs(old_view[0]-old[i]).max())
            grid,mean,lengths,eng,dft,tile=views(raw)
            n=int.from_bytes(hashlib.sha256(seed+k.encode()).digest()[:8],"little")%24
            pp=allperm[n]
            ordered[i],av[i],perm[i]=grid,mean,pp
            cross[np.arange(4),pp]+=1
            ctrl[str(n)]+=1
            errors=np.maximum(errors,[e0,eng,dft,tile]);seen.add(k)
            audit[day[i]].append([len(raw),min(lengths),max(lengths),prf/max(lengths),prf/min(lengths),prf/64.])
    assert seen==set(key) and errors[0]==0.
    assert np.all(cross.sum(0)==531) and np.all(cross.sum(1)==531)
    stats={}
    for d,records in sorted(audit.items()):
        r=np.array(records)
        stats[d]=dict(n=len(r),full_pulses=[int(r[:,0].min()),int(r[:,0].max())],
                      quarter_pulses=[int(r[:,1].min()),int(r[:,2].max())],
                      nominal_native_resolution_hz=[float(r[:,3].min()),float(r[:,4].max())],
                      pooled_bin_width_hz=[float(r[:,5].min()),float(r[:,5].max())])
    np.savez_compressed(cache/"views.npz",key=key,ordered=ordered,mean=av,permutation=perm)
    put(HERE/"admission.json",dict(accepted=len(seen),dates=stats,public_train_archive_bytes=arc.total,
        observed_permutation_counts=ctrl,identity_orders=ctrl["0"],slot_by_original_segment=cross.tolist(),
        max_full_rd_difference=errors[0],max_parseval_column_relative_rms=errors[1],
        max_direct_dft_relative=errors[2],max_mean_binning_error_as_fraction_of_peak=errors[3],
        fft_grid_length=256,output_doppler_bins=64,range_bins=64,all_early_and_late_crops_retained=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)


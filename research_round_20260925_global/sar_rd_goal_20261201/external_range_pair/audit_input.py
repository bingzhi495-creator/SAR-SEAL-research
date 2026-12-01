"""Independently recompute registered flood inputs from public tar members and inspect index conventions."""
import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import re
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import zstandard

HERE=Path(__file__).resolve().parent


def scan(path, callback, complete):
    with path.open("rb") as f, zstandard.open(f, mode="rb") as uncompressed:
        with tarfile.open(fileobj=uncompressed,mode="r|") as tf:
            try:
                for member in tf:
                    if member.isfile():
                        callback(Path(member.name).name, tf, member)
            except (EOFError,tarfile.ReadError,zstandard.ZstdError):
                if complete:raise


def db(p):
    return np.clip(10*np.log10(np.maximum(p/p.mean(),1.e-12)),-24,24)/24


def check(data):
    cache=data/HERE.name
    admitted=json.loads((HERE/"admission.json").read_bytes())
    scenes=json.loads((Path(os.environ["SAR_RD_RESEARCH_ROOT"])/"teacher_split_audit/overlap.json").read_bytes())["scenes"]
    blocked={r["slc_product"].upper() for r in scenes.values() if r["published_rd_split"]}
    output={}
    for fold,summary in admitted["split"].items():
        with np.load(cache/f"{fold}_admitted.npz") as f: arrays={k:f[k] for k in f.files}
        indices={str(k):i for i,k in enumerate(arrays["key"])}
        n=len(indices)
        assert n==summary["admitted"]==len(arrays["key"])
        seen={k:set() for k in ("metadata","raw","focused")}
        counters=Counter()
        max_error={"rd":0.,"slc":0.}
        def labels(name,tf,member):
            if not name.endswith(".xml"):return
            key=name.split("_")[-1][:-4]
            if key not in indices:return
            root=ET.fromstring(tf.extractfile(member).read())
            i=indices[key]
            product=root.findtext("SARData/SARProduct")
            assert product==arrays["product"][i] and product not in blocked
            assert product.split("_")[5][:8]==arrays["day"][i] and root.findtext("SARData/SLCSwath")==arrays["swath"][i]
            field=lambda k: [int(v) for v in root.findtext("ProcessingData/Corner_Coord/"+k).split()]
            size=int(arrays["slc_size"][i])
            spans=lambda v: max(v)-min(v)
            for axis in ("Sample","Line"):
                local=field("Scene_"+axis)
                parent=field("SARData_"+axis)
                counters[f"shape_{size}_{axis}_local_{min(local)}_to_{max(local)}_parent_span_{spans(parent)}"]+=1
            seen["metadata"].add(i)
        def focused(name,tf,member):
            match=re.search(r"_(\d+)_SLC_VH.tiff$",name)
            if not match or match[1] not in indices:return
            i=indices[match[1]]
            with tifffile.TiffFile(io.BytesIO(tf.extractfile(member).read())) as tiff:
                raw=tiff.asarray()
                tags={t.name for t in tiff.pages[0].tags.values()}
                if "ModelTiepointTag" in tags or "ModelTransformationTag" in tags:counters["tiff_georeference_tag"]+=1
            assert raw.shape==(arrays["slc_size"][i],)*2
            power=np.square(raw.real.astype("f8"))+np.square(raw.imag.astype("f8"))
            for k,rs,cs in (("focus",0,0),("focus_tr",0,-512),("focus_bl",-512,0),("focus_br",-512,-512)):
                p=power[rs:rs+512 if rs==0 else None,cs:cs+512 if cs==0 else None]
                small=p.reshape(64,8,64,8).sum((1,3))/64
                err=float(np.abs(db(small)-arrays[k][i]).max())
                assert err<6e-8
                max_error["slc"]=max(max_error["slc"],err)
            seen["focused"].add(i)
        def raw(name,tf,member):
            key=name.split("-FD_")[-1].split("_")[0]
            if "-vh-" not in name.lower() or key not in indices:return
            i=indices[key]
            fields=name.lower().split("-")
            product=arrays["product"][i].lower().split("_")
            assert (fields[0],fields[7],fields[8],fields[9])==(product[0],product[7],product[8],"iw"+arrays["swath"][i])
            assert max(fields[5],product[5])<min(fields[6],product[6])
            z=np.load(io.BytesIO(tf.extractfile(member).read()),allow_pickle=False)
            assert z.dtype==np.complex64 and z.shape[1]==512
            spectrum=np.fft.fft(z.astype("c16"),axis=0)
            coarse_range=(np.square(spectrum.real)+np.square(spectrum.imag)).reshape(len(z),64,8).mean(2)
            idx=np.floor((np.fft.fftfreq(len(z))+.5)*64).astype(int).clip(0,63)
            power=np.stack([coarse_range[idx==k].mean(0) for k in range(64)])
            err=float(np.max(np.abs(db(power)-arrays["rd"][i])))
            assert err<6e-8
            max_error["rd"]=max(max_error["rd"],err)
            seen["raw"].add(i)
        for kind,fn,complete in (("labels",labels,True),("patches",focused,False),("range_compressed_rescaled",raw,False)):
            path=cache/f"{fold}_{kind}_{summary['archive_prefix_bytes'][kind]}.zst"
            scan(path,fn,complete)
        assert all(group==set(range(n)) for group in seen.values())
        output[fold]=dict(checked=n,all_four_slc_origins=True,distinct_products=len(set(arrays["product"])),
                          distinct_from_fifteen_vessel_products=True,max_abs_input_errors=max_error,xml_index_and_tiff_counts=dict(counters))
    (HERE/"input_verification.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    check(parser.parse_args().data)

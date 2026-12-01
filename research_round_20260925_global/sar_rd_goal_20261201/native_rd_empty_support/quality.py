"""Recompute actual nonzero pixel fractions and SAFE-valid fractions of the previously admitted 155 windows."""
from argparse import ArgumentParser
from io import BytesIO
import os
from pathlib import Path
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
import zstandard

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
OLD=HERE.parent/"native_rd_empty_training"
sys.path[:0]=[str(OLD),str(ROOT),str(HERE.parent/"native_rd_focus_transfer")]
from train import empty_views,save
from focus_inputs import source_image,read
from focused_ceiling.extract import Parts
from rc_geolocation import ChipGeometry


def run(data):
    x,day,key,sw,tr,cal=empty_views(data)
    with np.load(data/OLD.name/"empty_focused.npz") as e:provided=e["safe_fraction"]
    idx={k:i for i,k in enumerate(key)}
    shape={str(r["patch"]):tuple(r["native_shape"]) for r in read(ROOT/"chart_detection/charts_private/train/index_private.json") if str(r["patch"]) in idx}
    safe=np.empty(len(key));nz=np.empty(len(key));err=0.
    for k,i in idx.items():
        xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
        assert xml.findtext("SARData/SARProduct").split("_")[5][:8]==day[i] and xml.findtext("SARData/SLCSwath")==sw[i]
        geom=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",shape[k])
        m=geom.valid(geom.pulse(np.arange(512))[:,None],np.arange(512)[None,:])
        safe[i]=np.count_nonzero(m)/m.size
    assert np.array_equal(safe,provided)
    arcdir=ROOT/"slc_local/range_cache/train/patches"
    parts=sorted(arcdir.glob("*.bin"))
    assert sum(q.stat().st_size for q in parts)==3709705662
    expected={f"DB_OPENSAR_VD_{k}_SLC_VH.tiff":i for k,i in idx.items()}
    seen=set()
    with zstandard.ZstdDecompressor().stream_reader(Parts(parts),closefd=False) as stream, tarfile.open(fileobj=stream,mode="r|") as tf:
        for rec in tf:
            name=Path(rec.name).name
            if name not in expected:continue
            i=expected[name]
            assert i not in seen and rec.isfile()
            raw=tifffile.imread(BytesIO(tf.extractfile(rec).read()))
            assert np.iscomplexobj(raw) and np.isfinite(raw).all() and raw.shape==(512,512)
            nz[i]=np.count_nonzero((raw.real!=0)|(raw.imag!=0))/raw.size
            view,_=source_image(raw);err=max(err,float(abs(x[i]-view).max()));seen.add(i)
            if len(seen)==len(expected):break
    assert len(seen)==155 and err<1.e-6
    ok=(safe>=.90)&(nz>=.90)
    def counts(m):
        return dict(n=int(m.sum()),valid_safe=int((m&(safe>=.9)).sum()),valid_nonzero=int((m&(nz>=.9)).sum()),
                    valid_both=int((m&ok).sum()),safe_only=int((m&(safe>=.9)&(nz<.9)).sum()),
                    actual_nonzero_only=int((m&(safe<.9)&(nz>=.9)).sum()))
    report=dict(train=counts(tr),cal=counts(cal),by_date_and_swath={d+"/IW"+s:counts((day==d)&(sw==s)) for d,s in sorted(set(zip(day,sw)))},
        safe_fraction_exactly_reproduced=True,complex_nonzero_metric="both real and imaginary zero means zero",
        max_view_error=err,min_train_raw_nonzero=float(nz[tr].min()),min_train_safe=float(safe[tr].min()))
    cache=data/HERE.name;cache.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(cache/"support.npz",safe=safe,actual_nonzero=nz,high=ok)
    save(HERE/"qualification.json",report)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    run(p.parse_args().data)


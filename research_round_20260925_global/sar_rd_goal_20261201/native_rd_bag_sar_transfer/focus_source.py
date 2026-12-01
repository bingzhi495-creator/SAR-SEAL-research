"""Read only the locked additions' focused original VH TIFFs, and rebuild training labels from their sources."""
import argparse
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
import sys,tarfile
from xml.etree import ElementTree as ET
import numpy as np
import tifffile,zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_rd_focus_transfer"))
from focus_inputs import source_image, TRAIN,CAL,TEST,read,put


def source_labels(study, keys, dates):
    mapped=read(study/"engineering_local/train_val_event_map.json")["events_by_product"]
    ys=[];ws=[];cells=[]
    for key,day in zip(keys,dates):
        if day in TEST:
            ys.append(-1);ws.append("");cells.append([]);continue
        xml=ET.parse(study/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml")
        product=xml.findtext("SARData/SARProduct"); assert product.split("_")[5][:8]==day
        ws.append(xml.findtext("SARData/SLCSwath"))
        objs=xml.findall(".//List_of_ships/Ship")
        assert objs
        labels=[];points=[]
        for obj in objs:
            c=obj.find("Centroid_Position")
            lat,lon=float(c.findtext("Latitude")),float(c.findtext("Longitude"))
            info=mapped[product][f"{lat:.7f},{lon:.7f}"]
            assert info["confidence"] in ("HIGH","MEDIUM") and info["is_vessel"] is not None
            labels.append(bool(info["is_vessel"]))
            pt=tuple(int(np.rint(float(c.findtext("Scene_"+tag))-1)) for tag in ["Line","Sample"])
            assert all(0<=v<=511 for v in pt);points.append(pt)
        ys.append(int(any(labels)));cells.append(points)
    return np.asarray(ys),np.asarray(ws),cells


def run(study,data,cache,out):
    sys.path.insert(0,str(study))
    from focused_ceiling.extract import Parts
    # Only the fixed IDs and dates carry over from the RD expansion; source roles are rebuilt.
    with np.load(data/"native_rd_bag_expansion/derived/extra.npz",allow_pickle=False) as e:
        keys,dates=e["key"],e["day"]
    with np.load(data/"native_rd_focus_transfer/paired.npz",allow_pickle=False) as old:
        base_key,day,focused=old["key"],old["day"],old["focused"]
    y,sw,c=source_labels(study,base_key,day)
    assert ((y==1)&np.isin(day,TRAIN)).sum()==232 and ((y==0)&np.isin(day,TRAIN)).sum()==66
    assert ((y==1)&np.isin(day,CAL)).sum()==72 and ((y==0)&np.isin(day,CAL)).sum()==7
    assert (y[np.isin(day,TEST)]==-1).all()
    ey,esw,cells=source_labels(study,keys,dates)
    expected={f"DB_OPENSAR_VD_{k}_SLC_VH.tiff":i for i,k in enumerate(keys)}
    meta=defaultdict(Counter);images=[None]*len(keys)
    archive=study/"slc_local/range_cache/train/patches"
    parts=sorted(archive.glob("*.bin"));size=sum(p.stat().st_size for p in parts)
    assert size==int((archive/"length.txt").read_text())==3709705662
    maxdiff=0.;seen=set()
    with zstandard.ZstdDecompressor().stream_reader(Parts(parts),closefd=False) as stream,tarfile.open(fileobj=stream,mode="r|") as tf:
        for member in tf:
            name=Path(member.name).name
            if name not in expected:continue
            i=expected[name];assert i not in seen and member.isfile()
            seen.add(i);m=meta[dates[i]];m["measured_tiffs"]+=1
            raw=tifffile.imread(BytesIO(tf.extractfile(member).read()))
            image,power=source_image(raw)
            if image is None:m["all_zero"]+=1;continue
            m["complete_512_by_512_finite_complex"]+=1
            count=0
            for rr,cc in cells[i]:
                m["reference_objects"]+=1
                m["positive_exact_focused_center"]+=int(power[rr,cc]>0)
                ok=power[max(rr-1,0):rr+2,max(cc-1,0):cc+2].max()>0
                m["positive_3_by_3_neighborhood"]+=int(ok);count+=int(ok)
            if count!=len(cells[i]):m["empty_reference_neighborhood_bag"]+=1;continue
            original=study/"slc_local/train"/name
            if original.is_file():
                other,_=source_image(tifffile.imread(original))
                err=float(np.max(abs(other-image)));assert err<1e-6
                maxdiff=max(maxdiff,err);m["existing_copy_checked"]+=1
            images[i]=image;m["included_ship" if ey[i] else "included_nonship"]+=1
    keep=np.array([v is not None for v in images])
    assert keep.any()
    np.savez_compressed(cache/"source.npz",key=base_key,day=day,swath=sw,y=y,x=focused,
        extra_key=keys[keep],extra_day=dates[keep],extra_swath=esw[keep],extra_y=ey[keep],extra_x=np.stack([q for q in images if q is not None]))
    put(out,dict(archive_bytes=size,requested=len(keys),matched=len(seen),missing=len(keys)-len(seen),included=int(keep.sum()),
        max_verified_local_copy_difference=maxdiff,source_supervision_rows=int((y>=0).sum())+int(keep.sum()),
        base_late_rows_with_source_class_in_fit_file=int((y[np.isin(day,TEST)]>=0).sum()),per_date=meta))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["study","data","cache","output"]:p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();a.cache.mkdir(parents=True,exist_ok=True);run(a.study,a.data,a.cache,a.output)

"""Audit publisher catalogues and the geometry attachment of one public training RAW patch."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import argparse
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
import zstandard

HERE=Path(__file__).resolve().parent
HF="https://huggingface.co"
DS="opensar-insight/vessel-detection-dataset"
MODEL="opensar-insight/vessel-detection-model"
DS_REV="e90a0c0465cfb8484b4f356ef968d976054f453a"
M_REV="d585f64625f03d7240f554a78eaec1f462139e65"
OLD_M="7efee49204d435779bdacea4b92d3b0b218211b6"
GH="https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/"
DATA=HF+"/datasets/"+DS+"/resolve/"+DS_REV+"/"
FOLD="https://raw.githubusercontent.com/selimsef/xview3_solution/558c15a979f889851b86a797518268944866e820/folds.csv"


def get(url):
    from acquire_positive import PublicSession
    for attempt in range(3):
        try:
            with PublicSession() as session:
                r=session.get(url,timeout=(8,30))
                r.raise_for_status()
                if "next" in r.links:raise ValueError("Additional catalogue page")
                return r.content
        except OSError:
            if attempt==2:raise


def table(url,cols,sep=","):
    return pd.read_csv(BytesIO(get(url)),usecols=cols,sep=sep,dtype=str)


def history(kind,name,revision):
    api=HF+"/api/"+kind+"/"+name
    refs=json.loads(get(api+"/refs"))
    commits=json.loads(get(api+"/commits/main"))
    assert refs["branches"]==[{"name":"main","ref":"refs/heads/main","targetCommit":revision}]
    assert not refs["tags"] and commits[0]["id"]==revision
    def tree(rev):
        rows=json.loads(get(api+"/tree/"+rev+"?recursive=true&limit=1000"))
        return {r["path"]:(r["lfs"]["oid"],int(r["size"])) for r in rows if r["path"].endswith(".tar.zst")}
    with ThreadPoolExecutor(4) as pool:return list(pool.map(tree,[r["id"] for r in commits]))


def product(value):
    s=value.upper().split("_")
    stamp=lambda x:datetime.strptime(x,"%Y%m%dT%H%M%S")
    return (s[0],int(s[-3]),s[-2]),stamp(s[-5]),stamp(s[-4])


def mapping(study):
    frames=table(GH+"dataset_generation_scripts/DVD_dataset_generation/scene_mapping.csv",["slc","raw","grd","ocn"],";")
    cross=pd.read_csv(study/"engineering_local/mapping.csv",usecols=["DATA_PARTITION","scene_id","GRD_product_identifier","SLC_product_identifier"])
    cross=cross[cross.DATA_PARTITION=="validation"].set_index("SLC_product_identifier")
    assert set(frames.slc)==set(cross.index) and not frames.slc.duplicated().any()
    folds=table(FOLD,["scene_id","fold"]).set_index("scene_id").fold.astype(int)
    assert set(cross.scene_id)==set(folds.index)
    reg=json.loads((study/"teacher_split_audit/overlap.json").read_text())["scenes"]
    old={v["slc_product"]:v["published_rd_split"] for v in reg.values() if v["published_rd_split"]}
    old_orbits={product(x)[0][:2] for x in old}
    old_days={product(x)[1].date() for x in old}
    result={}
    for name,rows in (("all",frames),("released",frames[frames.slc.isin(old)]),("names_without_released_chips",frames[~frames.slc.isin(old)])):
        keys,dates,duration=[],[],[]
        contained=fit=separated=ocn_identity=ocn_same_coverage=0
        for r in rows.itertuples():
            key,b,e=product(r.slc)
            key2,rb,re_=product(r.raw)
            key3,gb,ge=product(r.grd)
            key4,ob,oe=product(r.ocn)
            assert key==key2==key3 and min(e,ge)>max(b,gb) and cross.loc[r.slc,"GRD_product_identifier"].strip()==r.grd.strip()
            ocn_identity+=key==key4
            ocn_same_coverage+=key==key4 and min(e,oe)>max(b,ob)
            duration.append((min(e,re_)-max(b,rb)).total_seconds())
            contained+=rb<=b and re_>=e
            fit+=int(folds[cross.loc[r.slc,"scene_id"]]!=77)
            separated+=key[:2] not in old_orbits and b.date() not in old_days
            keys.append(key)
            dates.append(b.date())
        result[name]=dict(products=len(rows),distinct_satellite_orbit_datatake=len(set(keys)),distinct_days=len(set(dates)),
            outside_both_known_dates_and_absolute_orbits=separated,nominal_positive_intersection=sum(t>0 for t in duration),
            nominal_RAW_time_contains_SLC=contained,minimum_intersection_seconds=min(duration),
            R34_teacher_fit=fit,R34_teacher_held_out=len(rows)-fit,
            OCN_same_satellite_orbit_datatake=ocn_identity,OCN_also_intersects_SLC_time=ocn_same_coverage)
    return old,result


def filtered(old):
    rows=table(DATA+"yolo_dataset_filtered.csv",["file_name","split"])
    meta=table(GH+"pipeline/dvd_use_case/large_model/patch_vessel_metadata.csv",["split","xml_file","sar_product"]).drop_duplicates()
    rows["id"]=rows.file_name.str.extract(r"_VD_(\d+)\.png$")[0]
    rows["pol"]=rows.file_name.str.extract(r"OPENSAR_(V[VH])_")[0]
    meta["id"]=meta.xml_file.str.extract(r"_VD_(\d+)\.xml$")[0]
    assert rows.file_name.is_unique and not rows.isna().any().any()
    merged=rows.merge(meta[["split","id","sar_product"]],on=["split","id"],how="left",validate="many_to_one")
    assert not merged.sar_product.isna().any()
    summary={}
    for split,g in merged.groupby("split"):
        assert all(old[k]==split for k in g.sar_product)
        pol=g.groupby("id").pol.nunique()
        summary[split]=dict(filenames=len(g),distinct_patches=len(pol),both_polarizations=int((pol==2).sum()),
                            original_scenes=g.sar_product.nunique())
    return summary


def training_sample(study):
    from acquire_positive import PublicSession
    with PublicSession() as sess,sess.get(DATA+"train/train_raw.tar.zst",params={"training_header":"65535"},headers={"Range":"bytes=0-65535","Accept-Encoding":"identity"},stream=True,timeout=(8,25)) as r:
        assert r.status_code==206 and r.headers["Content-Range"].startswith("bytes 0-65535/")
        data=r.raw.read(65536)
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(data)) as dec,tarfile.open(fileobj=dec,mode="r|") as ar:
        first=next(v for v in ar if v.isfile())
        body=ar.extractfile(first)
        dims=np.frombuffer(body.read(8),dtype="<u4").astype(int)
        samples=np.frombuffer(body.read(128),dtype="<c8")
        assert first.size==8+8*int(np.prod(dims)) and np.isfinite(samples).all()
        m=re.fullmatch(r"raw/(s1[ab])-iw-raw-s-(v[hv])-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})-(IW[123])-VD_(\d+)\.dat",first.name,flags=re.I)
        sat,pol,begin,end,orbit,take,swath,fid=m.groups()
    target="DB_OPENSAR_VD_"+fid+".xml"
    with (study/"engineering_local/train_labels.tar.zst").open("rb") as f,zstandard.ZstdDecompressor().stream_reader(f) as dec,tarfile.open(fileobj=dec,mode="r|") as ar:
        it=next(v for v in ar if v.isfile() and Path(v.name).name==target)
        xml=ET.parse(ar.extractfile(it))
    key,s0,s1=product(xml.findtext(".//SARData/SARProduct"))
    assert key==(sat.upper(),int(orbit),take.upper()) and xml.findtext(".//SARData/SLCSwath").upper().endswith(swath[-1])
    assert begin.upper()<s1.strftime("%Y%m%dT%H%M%S") and end.upper()>s0.strftime("%Y%m%dT%H%M%S")
    corners=xml.find(".//Corner_Coord")
    assert all(len(corners.findtext(n).split())==4 for n in ("SARData_Line","SARData_Sample","Latitude","Longitude"))
    return dict(training_RAW_shape=dims.tolist(),finite_complex_prefix_samples=len(samples),file_bytes_match_shape=True,
                training_XML_same_satellite_orbit_datatake_swath_and_overlapping_time=True,corner_count=4)


def run(study):
    sys.path.insert(0,str(study))
    ds=history("datasets",DS,DS_REV)
    models=history("models",MODEL,M_REV)
    current=ds[0]
    old_objs={v for group in ds+models for v in group.values()}-set(current.values())
    legacy={k:v for group in models for k,v in group.items()}
    assert len(current)==12 and all(legacy[k]==v for k,v in current.items()) and len(old_objs)==1 and next(iter(old_objs))[1]==22
    stub=get(HF+"/"+MODEL+"/resolve/"+OLD_M+"/train/train_files.tar.zst")
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(stub)) as dec,tarfile.open(fileobj=dec,mode="r|") as ar:assert not list(ar)
    old,summary=mapping(study)
    repos=json.loads(get(HF+"/api/datasets?author=opensar-insight&limit=100"))
    out=dict(dataset_commits=len(ds),companion_model_commits=len(models),HF_organization_datasets=sorted(v["id"].split("/")[-1] for v in repos),
             released_archives=len(current),legacy_identical_LFS_archives=len(current),legacy_only_archive_names=sum(k.endswith("_files.tar.zst") for k in legacy),
             legacy_only_unique_content_objects=len(old_objs),legacy_training_placeholder_bytes=len(stub),legacy_training_placeholder_members=0,
             mapping=summary,reviewed_subset=filtered(old),training_member=training_sample(study),new_admitted_measured_products=0)
    (HERE/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--study",type=Path,default=HERE.parent)
    run(p.parse_args().study)

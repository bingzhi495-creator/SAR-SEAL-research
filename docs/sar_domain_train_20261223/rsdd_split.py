"""Derive 2736 / 74 / 740 Instance-RSDD subsets, preserving the released test roster."""
from collections import Counter
from pathlib import Path
import argparse, hashlib, json, re, sys, zlib
import cv2
import numpy as np
from pycocotools import mask

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import rsdd_fetch as fetch

def read(p):
    return json.loads(p.read_bytes())
def save(path,obj):
    raw=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode("utf8")
    if not path.exists():
        with path.open("xb") as f:f.write(raw)
    assert raw==path.read_bytes()
    return fetch.digest(raw)

def acquisitions(p):
    raw=p.read_bytes()
    assert fetch.digest(raw)=="b9c25ef594c1bccd7dd84aa4b08b5deaab40a5188c6a5c1c1458fbe52681c396"
    appendix=raw.decode("utf8").split("附表 1 RSDD-SAR数据集详细信息")[-1]
    pat=r"^\s*(\d+)\s+(GF-3|TerraSAR-X)\s+.*?\s+(\d+)(?:-(\d+))?\s*$"
    by_product={}
    for row in appendix.splitlines():
        found=re.match(pat,row)
        if found:
            scene,sensor,lo,hi=found.groups()
            for code in range(int(lo),int(hi or lo)+1):
                assert code not in by_product
                by_product[code]=(int(scene),sensor)
    assert set(by_product)==set(range(193)) and len({k[0] for k in by_product.values()})==125
    return by_product

def main(a):
    assert __debug__
    cv2.setNumThreads(1)
    meta=read(HERE.parent/"sar_transfer_20261223/results/rsdd_input.json")
    data={}
    for source,name in (("test","test"),("dev","val")):
        p=a.intake/(source+".json")
        assert fetch.digest(p.read_bytes())==meta["splits"][source]["sha256"]
        data[name]=read(p)
    src=a.annotations/"train.json"
    roster=fetch.subset(src,a.intake/"dev_images.json")
    assert len(roster)==2736
    by_product=acquisitions(a.paper)
    catalog=fetch.members(a.directory.read_bytes())
    dataset=read(src)
    images=[]
    for row in dataset["images"]:
        name=row["file_name"]
        if name in roster:
            scene,sensor=by_product[int(name.split("_")[0])]
            images.append(dict(row,sensor=sensor,acquisition_group=scene))
    ids={t["id"] for t in images}
    anns=[dict(t,id=t["id"]+1) for t in dataset["annotations"] if t["image_id"] in ids]
    data["train"]=dict(dataset,images=images,annotations=anns,categories=data["val"]["categories"])
    assert len(ids)==len(images)==2736 and len(anns)==3066
    assert ids.isdisjoint({t["id"] for t in data["val"]["images"]})
    assert len(set(roster))==2736
    pins={}
    seen=set()
    occupied={}
    groups={}
    folder=a.out/"images"
    for name in ("val","test","train"):
        db=data[name]
        rows=db["images"]
        groups[name]={r["acquisition_group"] for r in rows}
        values=Counter()
        record=hashlib.sha256()
        for row in rows:
            filename=row["file_name"]
            assert filename==Path(filename).name and filename not in seen
            assert (row["acquisition_group"],row["sensor"])==by_product[int(filename.split("_")[0])]
            seen.add(filename)
            dest=folder/filename
            if name!="train" and not dest.exists():
                with dest.open("xb") as f:f.write((a.intake/"images"/filename).read_bytes())
            raw=dest.read_bytes()
            member,_=catalog[filename]
            assert len(raw)==member.file_size and zlib.crc32(raw)==member.CRC
            assert raw[:2]==b"\xff\xd8" and row["width"]==row["height"]==512
            gray=cv2.imdecode(np.frombuffer(raw,"u1"),cv2.IMREAD_GRAYSCALE)
            assert gray.shape==(512,512)
            key=fetch.digest(str(gray.shape).encode()+gray.tobytes())
            assert key not in occupied,("gray duplicate",name,occupied.get(key))
            occupied[key]=name
            values[row["sensor"]]+=1
            record.update(hashlib.sha256(raw).digest())
        mask_ids=set()
        for t in db["annotations"]:
            assert t["id"]>0 and t["category_id"]==1 and not t["iscrowd"]
            assert t["id"] not in mask_ids and t["area"]>0
            mask_ids.add(t["id"])
            assert mask.area(mask.merge(mask.frPyObjects(t["segmentation"],512,512)))>0
        assert {r["id"] for r in rows}=={t["image_id"] for t in db["annotations"]}
        pins[name]=dict(images=len(rows),instances=len(mask_ids),jpg=record.hexdigest(),
                        acquisition_groups=len(groups[name]),sensor_images=values)
    assert len(occupied)==3550 and len(seen)==3550
    assert groups["val"].isdisjoint(groups["test"]|groups["train"])
    for name,db in data.items():
        pins[name]["sha256"]=save(a.out/(name+".json"),db)
        pins[name]["roster"]=save(a.out/(name+"_images.json"),db["images"])
    report=dict(name="rsdd",source=fetch.digest(Path(__file__).read_bytes()),splits=pins,
                source_total=2810,deduplicated=0,no_shared_gray=True,
                acquisition_overlap=dict(train_test=len(groups["train"]&groups["test"]),train_val=0,val_test=0),
                instance_train_sha256=fetch.TRAIN_HASH,zip_directory_sha256=fetch.CD_HASH,
                fetch=fetch.digest(Path(fetch.__file__).read_bytes()),archive_crc_verified=len(seen),
                note="Published test roster retained. Shared parent scenes exist across training and test. Validation is the earlier 74-image train subset.")
    save(a.report,report)
    print(report)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("intake","annotations","directory","paper","out","report"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())

"""Verify two public historical image/label releases without requesting infrastructure locations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path,PurePosixPath
import re

import numcodecs
import numpy as np
from PIL import Image

from archive import Archive, Public

HERE=Path(__file__).resolve().parent
FIG="https://api.figshare.com/v2/articles/24309469/versions/3"
ZEN="https://zenodo.org/api/records/20233826"


def decode(desc,buf):
    data=numcodecs.get_codec(desc["compressor"]).decode(buf)
    if desc["filters"]:
        assert len(desc["filters"])==1 and desc["filters"][0]["id"]=="vlen-utf8"
        return numcodecs.get_codec(desc["filters"][0]).decode(data)
    return np.frombuffer(data,dtype=desc["dtype"]).reshape(desc["chunks"],order=desc["order"])


def zarr_vector(archive,folder):
    parts=archive.directory(folder)
    meta=json.loads(parts.pop(".zarray"))
    sample=[int(k) for k in parts if k.isdigit()]
    assert sorted(sample)==list(range(len(sample)))
    return np.concatenate([decode(meta,parts[str(i)]) for i in sorted(sample)])[:meta["shape"][0]]


def gfw():
    with Public() as s:
        r=s.get(FIG,timeout=35);r.raise_for_status();meta=r.json()
        f,= [f for f in meta["files"] if f["name"]=="infra_tiles.zip"]
        assert meta["license"]["name"]=="CC BY 4.0"
        a=Archive(s,f["downloadUrl"] if "downloadUrl" in f else f["download_url"],f["size"])
        prefix="infra_tiles_v8.zarr"
        labels=zarr_vector(a,prefix+"/label").astype(str)
        train=zarr_vector(a,prefix+".index/train/all/train").astype(int)
        test=zarr_vector(a,prefix+".index/test/base").astype(int)
        assert np.array_equal(np.sort(np.r_[train,test]),np.arange(len(labels)))
        # No individual detection IDs, coordinates, optical thumbnails or test imagery are read.
        desc=json.loads(a.member(prefix+"/tiles_s1/.zarray"))
        assert desc["shape"]==[len(labels),100,100,2] and desc["chunks"]==[10,100,100,2]
        selected=[]
        for label in sorted(set(labels)):
            candidates=np.sort(train[labels[train]==label])
            ix=np.rint(np.linspace(0,len(candidates)-1,4)).astype(int)
            assert len(np.unique(ix))==4
            selected.extend((int(i),label) for i in candidates[ix])
        def sample(item):
            idx,label=item
            chunk=decode(desc,a.member(f"{prefix}/tiles_s1/{idx//10}.0.0.0"))
            x=chunk[idx%10]
            assert x.shape==(100,100,2) and x.dtype==np.uint8
            return label,bool(all(np.ptp(x[:,:,j])>0 for j in range(2))),bool(np.any(x[:,:,0]!=x[:,:,1]))
        with ThreadPoolExecutor(max_workers=4) as ex:
            examined=list(ex.map(sample,selected))
        return dict(doi="10.6084/m9.figshare.24309469.v3",rights=meta["license"]["name"],
            rows=len(labels),training_rows=len(train),evaluation_rows=len(test),
            labels_all=Counter(labels),labels_training=Counter(labels[train]),labels_evaluation=Counter(labels[test]),
            train_test_partition_complete_and_disjoint=True,inspected_train_chips_per_label=Counter(r[0] for r in examined),
            chips_both_bands_nonconstant=sum(r[1] for r in examined),chips_bands_differ=sum(r[2] for r in examined),
            read_image_dimensions=[100,100,2],image_dtype=desc["dtype"],compressed_archive_bytes=f["size"],
            zip_bytes_requested=a.bytes,inspected_fields=["label","training/evaluation index","tiles_s1"])


def floes():
    with Public() as s:
        r=s.get(ZEN,timeout=35);r.raise_for_status();meta=r.json()
        assert meta["metadata"]["license"]["id"]=="cc-by-4.0"
        f,=[f for f in meta["files"] if f["key"]=="DSI_Net_Dual_Label_Dataset.zip"]
        a=Archive(s,f["links"]["self"],f["size"])
        root="DSI_Net_Dual_Label_Dataset"
        def names(folder,suffix):
            prefix=root+"/"+folder+"/"
            return {k[len(prefix):-len(suffix)] for k in a.members if k.startswith(prefix) and k.endswith(suffix)}
        geom=names("Ice_floe_labels_labelme_json",".json")
        hh=names("Quicklook_HH","_hh.tif")
        hv=names("Quicklook_HV","_hv.tif")
        masks=names("Ice_water_labels",".tif")
        assert geom==hh==hv==masks
        order=sorted(geom)
        chosen=[order[i] for i in np.rint(np.linspace(0,len(order)-1,12)).astype(int)]
        product_re=re.compile(r"^(S1[ABCD]_EW_GRDM_1SDH_(\d{8})T\d{6}_\d{8}T\d{6}_\d+_[A-F0-9]+_[A-F0-9]+)_patch_")
        parents=[product_re.match(v) for v in order]
        assert all(parents)
        def tif(folder,base):
            with Image.open(BytesIO(a.member(f"{root}/{folder}/{base}.tif"))) as im:
                return np.asarray(im).copy()
        def sample(key):
            rec=json.loads(a.member(f"{root}/Ice_floe_labels_labelme_json/{key}.json"))
            assert PurePosixPath(rec["imagePath"].replace("\\","/")).stem==key
            x=tif("Quicklook_HH",key+"_hh");y=tif("Quicklook_HV",key+"_hv")
            iw=tif("Ice_water_labels",key)
            shape=(rec["imageHeight"],rec["imageWidth"])
            assert x.shape[:2]==y.shape[:2]==iw.shape[:2]==shape==(512,512)
            labels=Counter();positive=Counter();polys=0
            for obj in rec["shapes"]:
                label=obj["label"];labels[label]+=1
                pos=np.asarray(obj["points"],dtype=float)
                if obj["shape_type"]=="polygon" and pos.ndim==2 and pos.shape[1]==2 and len(pos)>=3 and np.isfinite(pos).all():
                    xs,ys=pos.T
                    area=.5*abs(xs@np.roll(ys,1)-ys@np.roll(xs,1))
                    if area>0 and xs.max()>=0 and ys.max()>=0 and xs.min()<shape[1] and ys.min()<shape[0]:
                        positive[label]+=1;polys+=1
            return dict(labels=labels,positive=positive,polygons=polys,dtype=str(x.dtype),array_shape=list(x.shape),
                hh_hv_nonconstant=bool(np.ptp(x)>0 and np.ptp(y)>0),bands_differ=bool(np.any(x!=y)),
                semantic_mask_nonconstant=bool(np.ptp(iw)>0))
        with ThreadPoolExecutor(max_workers=4) as ex:
            tables=list(ex.map(sample,chosen))
        counts=Counter();valid=Counter()
        for row in tables:
            counts.update(row["labels"]);valid.update(row["positive"])
        return dict(doi="10.5281/zenodo.20233826",rights="CC BY 4.0",matching_label_and_hh_hv_semantic_stems=len(order),
            parent_product_names=len({m[1] for m in parents}),parent_dates=len({m[2] for m in parents}),
            year_counts_by_patch=Counter(m[2][:4] for m in parents),
            inspected_patches=len(tables),inspected_parent_products=len({product_re.match(v)[1] for v in chosen}),
            verified_image_size_modes=Counter(str(r["array_shape"]) for r in tables),verified_dtype_modes=Counter(r["dtype"] for r in tables),
            labelme_shapes_by_class=counts,nondegenerate_overlapping_polygons_by_class=valid,
            inspected_chips_with_any_verified_polygon=sum(r["polygons"]>0 for r in tables),
            hh_hv_both_nonconstant=sum(r["hh_hv_nonconstant"] for r in tables),hh_hv_different=sum(r["bands_differ"] for r in tables),
            semantic_mask_nonconstant=sum(r["semantic_mask_nonconstant"] for r in tables),
            archive_exposes_curated_train_test_group=False if not any("split" in n.lower() for n in a.members) else None,
            compressed_archive_bytes=f["size"],zip_bytes_requested=a.bytes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=("gfw","floes"));args=p.parse_args()
    obj=gfw() if args.source=="gfw" else floes()
    (HERE/(args.source+".json")).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(obj,ensure_ascii=False),flush=True)

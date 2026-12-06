"""Audit complete public XML folds, valid geometric envelopes and exact archive admission."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import runpy
import tarfile
from xml.etree import ElementTree as ET

from pyproj import Transformer
import requests
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union
from shapely.validation import make_valid
import zstandard


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HF = ("https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/"
      "resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/")
TREE = (HF.split("/resolve")[0].replace("huggingface.co/datasets","huggingface.co/api/datasets")
        + "/tree/" + HF.rstrip("/").rsplit("/",1)[-1])
CODE = "https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ASF = "https://cmr.earthdata.nasa.gov/search/granules.json"
BUCKET = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
FOLDS = {"train":(466628,2671),"val":(54390,311),"test":(222414,1065)}
FORMAT = r"(S1[ABCD])_(IW|EW|S[1-6])_(SLC|RAW|GRDH|GRDM)__?[0-9A-Z]{4}_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_([0-9A-F]{4})"
EQUAL = Transformer.from_crs(4326,6933,always_xy=True)


def identifier(product):
    m = re.fullmatch(FORMAT,product.removesuffix(".SAFE"))
    if m is None:
        raise ValueError("Malformed Sentinel-1 identifier")
    satellite,mode,level,start,end,track,datatake,upid = m.groups()
    if start>=end:
        raise ValueError("Non-positive product duration")
    return dict(satellite=satellite,mode=mode,level=level,start=start,end=end,track=track,datatake=datatake,upid=upid)


def acquisition_key(a):
    return a["satellite"],a["track"],a["datatake"]


def fold_overlap(a,b):
    return acquisition_key(a)==acquisition_key(b) and max(a["start"],b["start"])<min(a["end"],b["end"])


def flag_kind(value):
    names={None:"missing","False":"explicit_nonship","True":"vessel"}
    if value not in names:
        raise ValueError("Unknown identity field value")
    return names[value]


def public(url, limit, *, params=None, headers=None, only_status=False):
    h={"Accept-Encoding":"identity"} | (headers or {})
    for step in range(3):
        try:
            with requests.get(url,params=params,headers=h,stream=True,auth=lambda r:r,timeout=(9,28)) as reply:
                proof=dict(source=url,status=reply.status_code)
                if only_status:
                    proof["range_requested"]=h.get("Range")
                    proof["range_returned"]=reply.headers.get("Content-Range")
                    proof["body_bytes"]=0
                    return None,proof
                if reply.status_code in (429,500,502,503,504):
                    reply.raise_for_status()
                if reply.status_code in (401,403,404):
                    return None,proof
                reply.raise_for_status()
                raw=reply.raw.read(limit+1,decode_content=True)
                if len(raw)>limit:
                    raise ValueError("Response exceeded the declared read size")
                proof |= dict(bytes=len(raw),sha256=sha256(raw).hexdigest(),pagination=bool(reply.headers.get("Link")))
                return raw,proof
        except requests.RequestException:
            if step==2:
                raise
    raise RuntimeError("Bounded request failed")


def time(text):
    return datetime.strptime(text,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def sample_geometry(obj):
    corners=obj.find(".//Corner_Coord")
    lat=list(map(float,corners.findtext("Latitude").split()))
    lon=list(map(float,corners.findtext("Longitude").split()))
    if len(lat)!=4 or len(lon)!=4:
        raise ValueError("Unexpected source footprint corners")
    polygon=Polygon(zip(lon,lat))
    if not polygon.is_valid or polygon.is_empty:
        raise ValueError("Invalid labelled crop footprint")
    return polygon


def collect(fold):
    expected, size=FOLDS[fold]
    data, receipt=public(f"{HF}{fold}/{fold}_labels.tar.zst",expected)
    if len(data)!=expected:
        raise ValueError("Archive did not match author tree size")
    samples={}
    records=Counter()
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(data)) as out, tarfile.open(fileobj=out,mode="r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            m=re.fullmatch(r"labels/DB_OPENSAR_VD_(\d+)\.xml",member.name)
            if not m or m[1] in samples or member.size>70000:
                raise ValueError("Unexpected label archive member or duplicate")
            sample=ET.parse(tf.extractfile(member)).getroot()
            product=sample.findtext(".//SARProduct")
            info=identifier(product)
            xml_start=sample.findtext(".//Time_Interval/Start").replace("_","T")
            xml_end=sample.findtext(".//Time_Interval/Stop").replace("_","T")
            if sample.findtext(".//SAR_Mission")!=info["satellite"] or (xml_start,xml_end)!=(info["start"],info["end"]):
                raise ValueError("Label source platform or timestamp mismatches product")
            all_obj=sample.findall(".//List_of_ships/Ship")
            flags=Counter(flag_kind(x.findtext("Is_Vessel")) for x in all_obj)
            for obj in all_obj:
                records[(flag_kind(obj.findtext("Is_Vessel")),obj.findtext("Confidence") or "missing")]+=1
            native=sample.findtext(".//L0_burst_id")
            paired=sample.findtext(".//L1_burst_id")
            geometry=sample_geometry(sample)
            samples[m[1]]=dict(product=product,swath=sample.findtext(".//SLCSwath"),geometry=geometry,
                               has_l0_index=native is not None and native.isdigit(),
                               has_l1_index=paired is not None and paired.isdigit(),
                               objects=len(all_obj),roles=flags,
                               native_box_objects=sum(x.find("BoundingBox_RC_Local") is not None for x in all_obj))
    if len(samples)!=size:
        raise ValueError("XML member count differs from the release")
    summary = dict(xml_count=len(samples), exact_products=len({x["product"] for x in samples.values()}),
                   swaths=Counter(x["swath"] for x in samples.values()), boxes_by_role_and_confidence={
                   f"{a}/{b}":v for (a,b),v in records.items()},
                   empty_object_list=sum(x["objects"]==0 for x in samples.values()),
                   XML_with_ship_record=sum(x["roles"]["vessel"]>0 for x in samples.values()),
                   XML_with_explicit_nonship_record=sum(x["roles"]["explicit_nonship"]>0 for x in samples.values()),
                   XML_with_L0_index=sum(x["has_l0_index"] for x in samples.values()),
                   XML_with_L1_index=sum(x["has_l1_index"] for x in samples.values()),
                   objects_with_RC_local_box=sum(x["native_box_objects"] for x in samples.values()),
                   source=receipt)
    return samples,summary


def read_review():
    data,proof=public(HF+"yolo_dataset_filtered.csv",21000)
    rows=defaultdict(lambda:defaultdict(set))
    t=csv.DictReader(StringIO(data.decode("utf-8-sig")))
    assert t.fieldnames==["file_name","split"]
    for row in t:
        m=re.fullmatch(r"DB_OPENSAR_(VV|VH)_VD_(\d+)\.png",row["file_name"])
        if not m or row["split"] not in FOLDS or m[1] in rows[row["split"]][m[2]]:
            raise ValueError("Unexpected duplicate or incorrect split in quality records")
        rows[row["split"]][m[2]].add(m[1])
    rule=CODE+"pipeline/dvd_use_case/large_model/scripts/filter_dataset.py"
    payload,code_proof=public(rule,180000)
    if b"labels_visible_on_rc_and_align + labels_visible_on_rc_and_align_partly" not in payload:
        raise ValueError("Publisher quality screen is not the pinned logic")
    return rows,proof,code_proof


def archive_status(id_,name):
    endpoint=CDSE+f"({id_})"
    path=endpoint+f"/Nodes({name})/Nodes"
    raw, nodes=public(path,55000)
    entries=json.loads(raw)["result"] if raw else []
    kind={x["Id"] for x in entries}
    node=endpoint+f"/Nodes({name})"
    probes={}
    dat=[]
    if "measurement" in kind:
        whole, proven=public(node+"/Nodes(measurement)/Nodes",55000)
        probes["measurement_listing"]=proven
        if whole:
            dat=sorted(x["Id"] for x in json.loads(whole)["result"] if x["Id"].endswith(".dat"))
    if not dat:
        dat=sorted(x for x in kind if x.endswith(".dat"))
    for item in dat:
        subpath = "/Nodes(measurement)" if item not in kind else ""
        _, probes[item]=public(node+subpath+f"/Nodes({item})/$value",0,
                               headers={"Range":"bytes=0-0"},only_status=True)
    _,probes["product_zip"]=public(endpoint+"/$zip",0,headers={"Range":"bytes=0-0"},only_status=True)
    return dict(safe_listing=nodes,observed_VV_or_VH_dat_nodes=len(dat),probes=probes)


def raw_geometry(slc):
    info=identifier(slc)
    cal_day=time(info["start"])
    low,high=cal_day.strftime("%Y-%m-%dT00:00:00Z"),cal_day.strftime("%Y-%m-%dT23:59:59Z")
    f=(f"Collection/Name eq 'SENTINEL-1' and ContentDate/Start ge {low} and ContentDate/Start lt {high} "
       f"and contains(Name,'_{info['datatake']}_') and startswith(Name,'{info['satellite']}_IW_')")
    args={"$filter":f,"$top":130,"$select":"Name,Id,ContentDate,GeoFootprint,Online"}
    raw, query=public(CDSE,100000,params=args)
    doc=json.loads(raw)
    if doc.get("@odata.nextLink"):
        raise ValueError("Catalogue query is unexpectedly incomplete")
    footprint_entry,=[x for x in doc["value"] if x["Name"]==slc+".SAFE"]
    def parse_clock(value):
        return datetime.fromisoformat(value.replace("Z","+00:00"))
    focus_clock=footprint_entry["ContentDate"]
    a,b=(parse_clock(focus_clock[k]) for k in ("Start","End"))
    exact=shape(footprint_entry["GeoFootprint"])
    if not exact.is_valid:
        raise ValueError("SLC public footprint not valid")
    path=CDSE+f"({footprint_entry['Id']})/Nodes({slc}.SAFE)/Nodes(manifest.safe)/$value"
    manifest,slc_receipt=public(path,100000)
    manifest_names=[]
    if manifest is not None:
        manifest_names=[Path(x.attrib["name"]).name for x in ET.fromstring(manifest).iter()
                        if x.attrib.get("role")=="Level-0 Product" and x.attrib.get("name")]
    candidates={}
    for x in doc["value"]:
        if "_RAW_" not in x["Name"]:
            continue
        parts=identifier(x["Name"])
        if not fold_overlap(info,parts):
            continue
        s=parse_clock(x["ContentDate"]["Start"])
        e=parse_clock(x["ContentDate"]["End"])
        if max(a,s)>=min(b,e):
            continue
        area=transform(EQUAL.transform,shape(x["GeoFootprint"]).intersection(exact)).area
        shared=(min(e,b)-max(s,a)).total_seconds()
        candidates[x["Name"]]=(x,shared,area,s<=a and b<=e)
    if not candidates:
        raise ValueError("No overlap in official RAW directory for the test SLC")
    readings=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        ls={name:pool.submit(archive_status,x["Id"],name) for name,(x,*_) in candidates.items()}
        for name,(x,shared,area,whole) in sorted(candidates.items()):
            ip=identifier(name)
            tag="-".join((ip["satellite"].lower(),"iw","raw","s","{pol}",ip["start"].lower(),
                          ip["end"].lower(),ip["track"],ip["datatake"].lower()))+".zarr"
            asfbody,asf=public(ASF,14000,params={"provider":"ASF","producer_granule_id":name.removesuffix(".SAFE"),"page_size":5})
            asf_entries=json.loads(asfbody)["feed"]["entry"]
            probes={}
            for pol in ("vv","vh"):
                prefix=BUCKET+"/"+tag.format(pol=pol)
                body, receipt=public(prefix,24000)
                receipt["entries"]=len(json.loads(body)) if body else None
                probes[pol]=receipt
            readings.append(dict(product=name,catalog_id=x["Id"],online=x.get("Online"),
                                 exact_strict_utc_overlap_seconds=round(shared,6), nominal_overlap_km2=round(area/1e6,6),
                                 RAW_contains_exact_catalogue_SLC_interval=whole,source_ASF=asf,
                                 ASF_exact_name_count=sum(z.get("producer_granule_id",z["title"]).removesuffix(".SAFE")==name.removesuffix(".SAFE")
                                     for z in asf_entries),
                                 anonymously_published_rfinject=probes,CDSE=ls[name].result()))
    geometry=dict(author_SLC_product=slc, SLC_catalogue_id=footprint_entry["Id"], SLC_catalogue_UTC=focus_clock, SLC_manifest_request=slc_receipt,
                  exact_source_RAW_in_production_manifest=manifest_names, official_data_take_query=query,
                  returned_records=len(doc["value"]), overlapping_RAW_candidates=readings,
                  no_verified_full_RAW_body_read=True)
    return slc,exact,{key:shape(row[0]["GeoFootprint"]) for key,row in candidates.items()},geometry


def area_summary(samples, reviewed, exact, ocean):
    polygon=transform(EQUAL.transform,exact)
    marine=polygon.intersection(ocean)
    def ag(rows):
        rows=list(rows)
        if not rows:
            return dict(XML_crops=0, geographic_footprint_km2=0., within_nominal_SLC_ocean_km2=0.)
        hull=unary_union([transform(EQUAL.transform,s["geometry"]) for s in rows])
        return dict(XML_crops=len(rows), geographic_footprint_km2=round(hull.area/1e6,6),
                    within_nominal_SLC_ocean_km2=round(hull.intersection(marine).area/1e6,6))
    all_rows=list(samples.values())
    flags=[row for k,row in samples.items() if reviewed.get(k)]
    whole=ag(all_rows)
    return dict(nominal_SLC_ocean_km2=round(marine.area/1e6,6), all_XML=whole,
                XML_with_raw_index=ag(s for s in all_rows if s["has_l0_index"]),
                quality_subset_either_polarization=ag(flags),
                quality_subset_both_polarizations=ag(row for k,row in samples.items() if len(reviewed.get(k,()))==2),
                quality_subset_with_L0_index=ag(s for s in flags if s["has_l0_index"]),
                area_is_nominal_geometric_union_not_evaluated=True)


def run(cache):
    with ThreadPoolExecutor(max_workers=5) as pool:
        tab={k:pool.submit(collect,k) for k in FOLDS}
        review=pool.submit(read_review)
        tree=pool.submit(public,TREE,9000,params={"recursive":"true","expand":"false"})
        reviewed, review_proof, review_code=review.result()
        tree_raw,tree_proof=tree.result()
        members={r["path"]:r["size"] for r in json.loads(tree_raw)}
        frames, counts={},{}
        for fold,job in tab.items():
            for key in ("labels","raw","range_compressed_rescaled"):
                assert members[f"{fold}/{fold}_{key}.tar.zst"]>0
            samples, counts[fold]=job.result()
            frames[fold]=samples
            if not reviewed[fold].keys()<=samples.keys():
                raise ValueError("Quality-selected XMLs were not all mapped")
            by=counts[fold]
            by["quality_selected_pol_records"]=dict(Counter(pol for x in reviewed[fold].values() for pol in x))
            by["quality_selected_unique_XML"]=len(reviewed[fold])
            by["quality_selected_in_both_pols"]=sum(len(x)==2 for x in reviewed[fold].values())
    keys_by_split={f:set(s["product"] for s in m.values()) for f,m in frames.items()}
    products=set.union(*keys_by_split.values())
    if len(products)!=15 or len(set.union(*(set(v) for v in frames.values())))!=sum(len(v) for v in frames.values()):
        raise ValueError("Published product or split count changed")
    raw_source=runpy.run_path(str(ROOT/"sarfish_holdout_honduras_reference"/"probe.py"))
    registry=raw_source["registry"](cache)
    product_keys={k:identifier(k) for k in products}
    raw_keys={k:identifier(k) for k in registry}
    joins={f:dict(compatible_names=sum(acquisition_key(product_keys[s])==acquisition_key(r)
                                      for s in names for r in raw_keys.values()),
                  absolute_orbit_data_take_and_time=sum(fold_overlap(product_keys[s],r)
                                      for s in names for r in raw_keys.values()))
           for f,names in keys_by_split.items()}
    relations={f"{i}/{j}":dict(exact_product_intersection=len(keys_by_split[i]&keys_by_split[j]),
                              same_acquisition_time_pairs=sum(fold_overlap(product_keys[a],product_keys[b])
                               for a in keys_by_split[i] for b in keys_by_split[j]))
               for k,i in enumerate(FOLDS) for j in list(FOLDS)[k+1:]}
    ocean_path=cache/"ocean.json"
    raw_ocean=ocean_path.read_bytes()
    if sha256(raw_ocean).hexdigest()!="f9696a1337c746a0f6c8c13bc60d0f230d2ef8d105198d5657726c8f8e763fc2":
        raise ValueError("Only the registered Natural Earth coastline is admitted")
    ocean_source=shape(json.loads(raw_ocean)["features"][0]["geometry"])
    by_test={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, geom, raw_footprints, details in pool.map(raw_geometry,sorted(keys_by_split["test"])):
            close=ocean_source.intersection(box(*geom.bounds))
            ocean=make_valid(transform(EQUAL.transform,close))
            filtered={k:s for k,s in frames["test"].items() if s["product"]==name}
            by_test[name]=details | area_summary(filtered,reviewed["test"],geom,ocean)
            for candidate in by_test[name]["overlapping_RAW_candidates"]:
                common=geom.intersection(raw_footprints[candidate["product"]])
                candidate["author_coverage_in_nominal_SLC_and_RAW"]=area_summary(filtered,reviewed["test"],common,ocean)
    author_test_reads={}
    for name in ("raw","range_compressed_rescaled"):
        path=f"test/test_{name}.tar.zst"
        max_read=256*1024
        want=f"bytes=0-{max_read-1}"
        link=HF+path
        with requests.get(link, params={"opensar_admission_prefix":"zstd-frame-256KiB"},
                          headers={"Range":want,"Accept-Encoding":"identity"},auth=lambda r:r,
                          timeout=(9,35),stream=True) as reply:
            expected=f"bytes 0-{max_read-1}/{members[path]}"
            if reply.status_code!=206 or reply.headers.get("Content-Range")!=expected:
                raise ValueError("Published range archive did not enforce the requested cap")
            payload=reply.raw.read(max_read+1)
        if len(payload)!=max_read or payload[:4]!=b"\x28\xb5\x2f\xfd":
            raise ValueError("Invalid published zstd prefix")
        reader=zstandard.ZstdDecompressor().stream_reader(BytesIO(payload))
        with reader:
            header=reader.read(512)
        tar=tarfile.TarInfo.frombuf(header,encoding="utf8",errors="strict")
        kind="npy" if tar.name.endswith(".npy") else ("directory" if tar.isdir() else "other")
        author_test_reads[name]=dict(source=link,status=206,range_requested=want,range_returned=expected,
                                     archive_size_bytes=members[path],body_bytes=len(payload),
                                     sha256=sha256(payload).hexdigest(),author_tar_header_valid=True,
                                     first_entry_is_file=tar.isfile(),first_entry_kind=kind,
                                     scientific_samples_decoded=0)
    return dict(author_test_archive_range_headers=author_test_reads, revision=HF.rstrip("/").rsplit("/",1)[-1],fold_statistics=counts,
                joined_public_RFInject_products=len(raw_keys), fold_pairs_on_sensor_orbit_take_and_time=joins,
                author_fold_relationship=relations, test_source_readings=by_test, quality_CSV=review_proof,
                release_tree=tree_proof, quality_review_rule=review_code, training_steps=0, official_scoring=False,
                new_independent_fully_reviewed_sea_km2=0,
                archived_input_available_by_author_crop_only=all(members[f"{k}/{k}_raw.tar.zst"]>0 for k in FOLDS))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("catalogue_cache",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data=run(a.catalogue_cache)
    text=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")
    with a.output.open("xb") as f:
        f.write(text)
    print("All source XMLs, fold overlap, test metadata and anonymous admission checked.",flush=True)


if __name__=="__main__":
    main()

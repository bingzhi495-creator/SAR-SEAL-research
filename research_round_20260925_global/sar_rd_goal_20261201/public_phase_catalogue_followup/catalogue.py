"""Reproduce the public catalogue checks. Read civil port assets only."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import numpy as np
from urllib.parse import quote
from xml.etree import ElementTree as ET

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/HERE.name/"private"
sys.path.insert(0,str(HERE.parent/"public_xband_phase_history"))
import admit
sys.path.insert(0,str(Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))/"denmark_sar_teacher/private/geodeps"))

CONTEST=admit.CAT+"capella-open-data-ieee-data-contest/collection.json"
MARITIME=admit.CAT+"capella-open-data-by-use-case/capella-open-data-maritime/collection.json"
PREFIX="sar-data/tasks/Port of Newark (NY/"
IEEE="https://www.grss-ieee.org/community/technical-committees/2026-data-fusion-contest/"
NOTEBOOK="https://www.grss-ieee.org/wp-content/uploads/2026/02/STAC_to_CSV.ipynb_.zip"
YOLO="https://api.github.com/repos/veastwa/YOLO-RC"


def names(data):
    return {r["href"].split("/")[-1].removesuffix(".json") for r in data["links"] if r["rel"]=="item"}


def family(name):
    platform,sensor,mode,product,pol,start,end=name.split("_")
    return platform,sensor,mode,pol,start,end


def pair(base,stac):
    from pyproj import Geod
    from shapely import force_2d
    from shapely.geometry import mapping,shape
    d=CACHE/"newark";d.mkdir(exist_ok=True)
    cp=base+"_CPHD.cphd";sic=base+"_SICD.nitf"
    head,_=admit.get(cp,d/"cphd.head",(0,1023))
    fields=dict(v.split(" := ",1) for v in head.split(b"\x0c\n")[0].decode().splitlines() if " := " in v)
    pos=int(fields["XML_BLOCK_BYTE_OFFSET"]);length=int(fields["XML_BLOCK_SIZE"])
    x=admit.clean(admit.get(cp,d/"cphd.xml",(pos,pos+length-1))[0])
    data=x.find("Data");channel,=data.findall("Channel")
    assert data.findtext("SignalArrayFormat")=="CF8" and x.findtext("Global/DomainType")=="FX"
    nv,nc=[int(channel.findtext(k)) for k in ("NumVectors","NumSamples")]
    inc=int(fields["SIGNAL_BLOCK_BYTE_OFFSET"])+int(channel.findtext("SignalArrayByteOffset"))+8*(nv//2*nc+nc//2)
    signal=admit.get(cp,d/"signal.bin",(inc,inc+128*8-1))[0]
    iq=np.frombuffer(signal,dtype=">f4").reshape(-1,2)
    assert np.isfinite(iq).all() and np.any(iq!=0)
    nph,rec=admit.get(sic,d/"sicd.head",(0,2047))
    assert nph[:9]==b"NITF02.10" and nph[119:120]==b"U" and int(nph[342:354])==rec["total"]
    n=rec["total"];tail=admit.get(sic,d/"sicd.tail",(n-262144,n-1))[0]
    xml=re.search(rb"<SICD\b.*?</SICD>",tail,re.S).group()
    f=admit.clean(xml)
    ss=x.findtext("Global/Timeline/CollectionStart")
    assert (x.findtext("CollectionID/CoreName"),ss)==(f.findtext("CollectionInfo/CoreName"),f.findtext("Timeline/CollectStart"))
    tx_field=x.find("PVP/TxTime")
    assert tx_field.findtext("Format")=="F8"
    stride=int(data.findtext("NumBytesPVP"));pvp=int(fields["PVP_BLOCK_BYTE_OFFSET"])+int(channel.findtext("PVPArrayByteOffset"))
    clocks=[]
    for i in (0,nv//2,nv-1):
        raw=admit.get(cp,d/f"pvp_{i}.bin",(pvp+i*stride,pvp+(i+1)*stride-1))[0]
        clocks.append(float(np.frombuffer(raw,">f8",count=1,offset=8*int(tx_field.findtext("Offset")))[0]))
    assert np.all(np.diff(clocks)>0)
    duration=float(f.findtext("Timeline/CollectDuration"))
    assert abs(clocks[0])<.02 and abs(clocks[-1]-duration)<.002
    pc=admit.cornerpoly(x,"SceneCoordinates/ImageAreaCornerPoints");pf=admit.cornerpoly(f,"GeoData/ImageCorners")
    g=force_2d(shape(stac["geometry"]))
    common=pc.intersection(pf).intersection(g)
    area=lambda geom:abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0])/1e6
    overlap=area(common);fraction=overlap/min(area(pc),area(pf))
    assert fraction>.99
    (d/"common_geometry.geojson").write_text(json.dumps(mapping(common)),encoding="utf8")
    return dict(CPHD=cp,SICD=sic,GEC=base+"_GEC.tif",catalogue_item=base+".stac.v2.json",start_utc=ss,tx_first_last_s=[clocks[0],clocks[-1]],
                focused_duration_s=duration,equal_core_name_and_start=True,native_format="CF8",native_domain="FX",
                native_shape=[nv,nc],actual_nonzero_complex_samples_out_of_128=int(np.any(iq!=0,axis=1).sum()),
                polarization=f.findtext("ImageFormation/TxRcvPolarizationProc"),
                focused_shape=[int(f.findtext("ImageData/"+k)) for k in ("NumRows","NumCols")],
                area_km2=dict(cphd=area(pc),sicd=area(pf),stac=area(g),intersection=overlap),
                intersection_fraction_of_smaller_product=fraction,iou=area(pc.intersection(pf))/area(pc.union(pf)),
                geometry_check="The earlier Savannah overlap diagnostic required IoU > 0.45. Here the SICD area is substantially larger; the entire smaller footprint is in both products and independent core and clock metadata agree. Admission uses the actual three-way intersection.")


def run():
    from io import BytesIO
    from zipfile import ZipFile
    CACHE.mkdir(parents=True,exist_ok=True)
    def receive(url,filename):
        return admit.get(url,CACHE/filename)[0]
    notebook=receive(NOTEBOOK,"examples.zip")
    with ZipFile(BytesIO(notebook)) as z:
        plain,=[s for s in z.namelist() if s.endswith("ipynb") and not any(v.startswith(".") or v=="__MACOSX" for v in s.split("/"))]
        cells=json.loads(z.read(plain))["cells"]
        assert any(CONTEST in "".join(row["source"]) for row in cells)
    j=json.loads(receive(CONTEST,"contest.json"))
    m=json.loads(receive(MARITIME,"maritime.json"))
    a=names(j);w=names(m);ac={family(k) for k in a};wc={family(k) for k in w}
    geo={family(k) for k in a if "_GEO_" in k};slc={family(k) for k in a if "_SLC_" in k}
    overlap=len(ac&wc)
    def seconds(k):
        return datetime.strptime(k[4],"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp()
    maritime_clocks=[(k,seconds(k)) for k in wc]
    near=sum(any(k[:4]==m[:4] and abs(seconds(k)-ts)<=2 for m,ts in maritime_clocks) for k in ac)
    dates=[k[4] for k in ac]
    contest=dict(source=CONTEST,organizer=IEEE,official_notebook=NOTEBOOK,maritime_catalog=MARITIME,
                 published_collection_id=j["id"],item_count=len(a),item_product_counts=dict(Counter(k.split("_")[3] for k in a)),
                 listed_first_last_acquisition_start_codes=[min(dates),max(dates)],
                 match_key="platform, imaging mode, polarization, start and end seconds in identifier",
                 unique_acquisition_window_keys=len(ac),exact_geo_slc_keys=len(geo&slc),
                 maritime_items=len(w),maritime_source_overlap_identical_item=len(a&w),
                 maritime_overlap_on_acquisition_key=overlap,contest_keys_with_same_platform_mode_pol_start_within_2s=near,
                 listed_label_assets=[k for k in j.get("item_assets",{}) if any(s in k.lower() for s in ("label","bbox","mask","vessel"))],
                 catalogue_declared_license=j["license"],explicit_license_links=[x["href"] for x in j["links"] if x["rel"]=="license"],
                 status="No listed contest CPHD item. The organizer describes selected CPHD in principle. Sibling assets outside this catalogue were not exhausted. No military or unclassified scene was opened.")
    repo=json.loads(receive(YOLO,"rc_repo.json"));branch=repo["default_branch"]
    commit=json.loads(receive(YOLO+"/commits/"+branch,"rc_commit.json"))["sha"]
    tree=json.loads(receive(YOLO+"/git/trees/"+commit+"?recursive=1","rc_tree.json"))
    assert not tree["truncated"]
    files=[x["path"].lower() for x in tree["tree"] if x["type"]=="blob"]
    readme_url=f"https://raw.githubusercontent.com/veastwa/YOLO-RC/{commit}/README.md"
    readme=receive(readme_url,"rc_readme.md").decode()
    assert "normalized" in readme and "bounding-box" in readme
    page="https://radars.ac.cn/web/data/getData?newsColumnId=957d0380-8828-41a0-b23f-a837cf0560c4&pageType=en"
    with admit.S.get(page,stream=True,timeout=(10,30)) as rr: status=rr.status_code
    rc=dict(author_doi="https://doi.org/10.1109/LGRS.2024.3366749",replication_study="https://doi.org/10.3390/rs18213669",
            author_code=readme_url,code_commit=commit,author_dataset_page=page,dataset_page_http=status,
            code_tree_files=len(files),binary_raw_or_complex_file_extensions_in_tree=sum(k.endswith((".raw",".npy",".npz",".cphd",".mat",".h5",".slc")) for k in files),
            image_label_convention="Normalized object boxes in RC image coordinates as documented by authors' detector",
            data_license_verified=False,real_measured_pulse_field_verified=False,
            independent_background_negative_audit=None,
            interpretation="The published construction applies inverse image formation, including for the real-scene test inputs. Useful as a separate construction benchmark, not an independent sensor-readout benchmark.")
    # Independent port chosen by catalogue name and eligibility for US historical reference prior to brightness.
    listing=ET.fromstring(receive(admit.UM+"?list-type=2&prefix="+quote(PREFIX,safe=""),"port-list.xml"))
    assert listing.findtext("{*}IsTruncated")=="false"
    keys=[a.findtext("{*}Key") for a in listing.findall("{*}Contents")]
    cp,=[k for k in keys if k.endswith("_CPHD.cphd") and k.rsplit("/",1)[-1][:4]<'2025']
    base=cp.removesuffix("_CPHD.cphd");ext=(".stac.v2.json","_SICD.nitf","_GEC.tif")
    assert all(base+x in keys for x in ext)
    url=admit.UM+quote(base)
    stac=json.loads(receive(url+ext[0],"newark_stac.json"))
    meta=pair(url,stac)
    meta.update(provider_parent_prefix_entries=len(keys),pre2025_cphd_in_prefix=1)
    meta["port_operator"]="https://www.panynj.gov/port/en/our-port/history.html"
    meta["license"]="https://registry.opendata.aws/umbra-open-data/"
    out=dict(catalogue_cached_utc=json.loads((CACHE/"contest.json.receipt").read_bytes())["accessed_utc"],
             contest=contest,rcship=rc,historical_commercial_pair=meta)
    (HERE/"catalogue.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()

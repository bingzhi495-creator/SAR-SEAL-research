"""Inspect two named July development acquisitions only. Anonymous metadata and bounded byte ranges."""
from concurrent.futures import ThreadPoolExecutor
import base64
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit, urljoin
from xml.etree import ElementTree as ET

import numpy as np
import tifffile
from shapely.geometry import Point, shape
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession
from rc_geolocation import ChipGeometry

CD="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
SARFISH="https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/resolve/main"
DAYS={
    "20200706":("S1A_IW_SLC__1SDV_20200706T074222_20200706T074242_033331_03DC92_2526",
                "S1A_IW_RAW__0SDV_20200706T074219_20200706T074242_033331_03DC92_79AE","C1214470561-ASF"),
    "20200719":("S1B_IW_SLC__1SDV_20200719T055553_20200719T055620_022536_02AC5E_ABAE",
                "S1B_IW_RAW__0SDV_20200719T055550_20200719T055623_022536_02AC5E_9C26","C1327985647-ASF")}


def restricted_range(session,url):
    hops=[]
    for _ in range(7):
        with session.get(url,headers={"Range":"bytes=0-127","Accept-Encoding":"identity"},timeout=(15,30),
                         stream=True,allow_redirects=False) as r:
            host=urlsplit(url).hostname
            hops.append({"host":host,"status":r.status_code})
            if r.is_redirect:
                url=urljoin(url,r.headers["Location"])
                if urlsplit(url).hostname in {"urs.earthdata.nasa.gov","identity.dataspace.copernicus.eu"}:
                    return {"hops":hops,"login_redirect":urlsplit(url).hostname,"archive_bytes_verified":0}
                continue
            data=r.raw.read(128) if r.status_code in (200,206) else b""
            return {"hops":hops,"response_range":r.headers.get("Content-Range"),"archive_bytes_verified":len(data) if data.startswith(b"PK\x03\x04") else 0}
    raise ValueError("Too many redirects")


def bytes_at(s,u,a,b):
    if b-a+1>3_000_000:
        raise ValueError("Probe exceeds size budget")
    with s.get(u,headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},stream=True,timeout=(15,40)) as r:
        if r.status_code!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {a}-{b}/"):
            raise ValueError("Range unsupported, status "+str(r.status_code))
        data=r.raw.read(b-a+1)
    assert len(data)==b-a+1
    return data


def focused_tile(s,grd,day):
    u=("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/7/"+str(int(day[-2:]))+
       "/IW/DV/"+grd+"/measurement/iw-vh.tiff")
    header=bytes_at(s,u,0,65535)
    with tifffile.TiffFile(BytesIO(header)) as t:
        p=t.pages[0]
        # Full-scene midpoint tile, selected independently of source labels and published chip positions.
        ty=p.shape[0]//2//p.tilelength
        tx=p.shape[1]//2//p.tilewidth
        i=ty*((p.shape[1]+p.tilewidth-1)//p.tilewidth)+tx
        start=p.dataoffsets[i]
        size=p.databytecounts[i]
        decoded=p.decode(bytes_at(s,u,start,start+size-1),i)[0]
        return dict(product=grd,full_raster_shape=list(p.shape),tile_shape=list(decoded.squeeze().shape),
                    pixel_dtype=str(decoded.dtype),nonzero_pixel_count=int(np.count_nonzero(decoded)),
                    traffic_bytes=65536+size,selection="archive tile containing full-scene raster midpoint, no labels or proposals consulted",url=u)


def catalog(day):
    slc,raw,collection=DAYS[day]
    s=PublicSession()
    def query(filt):
        r=s.get(CD,params={"$filter":filt,"$select":"Name,Id,Online,ContentLength","$top":100},timeout=30)
        r.raise_for_status()
        return r.json()["value"]
    raw_match,=query("Name eq '"+raw+".SAFE'")
    slc_match,=query("Name eq '"+slc+".SAFE'")
    r=s.get(CMR,params={"collection_concept_id":collection,"producer_granule_id":raw},timeout=30)
    r.raise_for_status()
    entries=r.json()["feed"]["entry"]
    if not entries:
        r=s.get(CMR,params={"collection_concept_id":collection,"granule_ur":raw+"-RAW"},timeout=30)
        r.raise_for_status()
        entries=r.json()["feed"]["entry"]
    ent,=entries
    assert ent["title"]==raw+"-RAW"
    asf=next(x["href"] for x in ent["links"] if x["href"].endswith(raw+".zip"))
    cd_download="https://download.dataspace.copernicus.eu/odata/v1/Products("+raw_match["Id"]+")/$value"
    # Exact coincident GRD product from the published SARFish correspondence table.
    source=("https://api.github.com/repos/DIUx-xView/SARFish/contents/reference/labels/xView3_SLC_GRD_correspondences.csv"
            "?ref=bfef9694946d192ce7f66c5c5f97d5be364de02c")
    response=s.get(source,timeout=25)
    response.raise_for_status()
    meta=response.json()
    if not meta.get("content"):
        response=s.get(meta["git_url"],timeout=25)
        response.raise_for_status()
        meta=response.json()
    text=base64.b64decode(meta["content"]).decode("utf-8-sig")
    rows=[row for row in csv.DictReader(StringIO(text)) if slc in row.values()]
    row,=rows
    grd=next(v for v in row.values() if v and "_IW_GRDH_" in v)
    sar_zip=SARFISH+"/SLC/validation/"+slc+".SAFE.zip"
    return dict(raw=raw,slc=slc,grd=grd,cmr_concept=ent["id"],cmr_raw_download=asf,cdse_raw=raw_match,cdse_slc=slc_match,
                asf_raw_bytes=restricted_range(s,asf),cdse_raw_bytes=restricted_range(s,cd_download),
                sarfish_slc_header=restricted_range(s,sar_zip),focused_grd=focused_tile(s,grd,day))


def geometry(day):
    slc=DAYS[day][0]
    geom=ROOT/"third_development_footprint/additional"/day/"private"
    selection=json.loads((geom/"selection.json").read_text())
    assert selection["product"]==slc
    native=ROOT/"third_development_signal/additional"/day/"private/native"
    safe=ROOT/"engineering_local/safe_annotations"/slc
    keys=set(selection["chart_ids"])
    assert len(list(native.glob("*-vh-*_rescaled.npy")))==len(keys)
    all_grid=set()
    sizes={}
    for sw in (1,2,3):
        doc=ET.parse(safe/(f"IW{sw}.xml"))
        lines=int(doc.findtext(".//linesPerBurst"))
        cols=int(doc.findtext(".//samplesPerBurst"))
        sizes[sw]=lines
        for burst,b in enumerate(doc.findall(".//burstList/burst")):
            first,last=[np.fromstring(b.findtext(n),dtype=int,sep=" ") for n in ("firstValidSample","lastValidSample")]
            for i in range(lines//512):
                lo,hi=first[i*512:(i+1)*512],last[i*512:(i+1)*512]
                for j in range(cols//512):
                    valid=np.where((lo>=0)&(hi>=0),np.clip(np.minimum(hi,j*512+511)-np.maximum(lo,j*512)+1,0,512),0)
                    if valid.sum()>=.75*512**2:
                        all_grid.add((sw,burst,i,j))
    published={}
    keys_at={}
    for k in keys:
        xml=ET.parse(ROOT/"intake_local/full_labels/train"/("DB_OPENSAR_VD_"+k+".xml"))
        assert xml.findtext("SARData/SARProduct")==slc
        sw=int(xml.findtext("SARData/SLCSwath")); c=xml.find("ProcessingData/Corner_Coord")
        x=int(float(c.findtext("SARData_Sample").split()[0]))-1
        y=int(float(c.findtext("SARData_Line").split()[0]))-1
        burst,line=divmod(y,sizes[sw])
        assert x%512==0 and line%512==0
        pos=(sw,burst,line//512,x//512)
        assert pos not in published
        published[pos]=len(xml.findall(".//List_of_ships/Ship"))
        keys_at[pos]=k
    adjacent=dict(horizontal=sum((s,b,i,j+1) in published for s,b,i,j in published),
                  vertical=sum((s,b,i+1,j) in published for s,b,i,j in published))
    blocks=sum(all((s,b,i+di,j+dj) in published for di,dj in [(0,1),(1,0),(1,1)]) for s,b,i,j in published)
    with (geom/"source.csv").open(encoding="utf-8-sig") as f:
        upstream=list(csv.DictReader(f))
    return dict(n_published=len(published),n_zero_xml=sum(v==0 for v in published.values()),
                all_published_aligned_to_fixed_grid=True,approx_possible_tiles_ge75pct_safe_valid=len(all_grid),
                released_and_ge75pct_valid=len(all_grid&set(published)),eligible_missing=len(all_grid-set(published)),
                published_neighbor_pairs_same_burst=adjacent,published_2x2_blocks_same_burst=blocks,
                adjacent_native_excerpt=seam_probe(keys_at,native,geom),
                full_scene_sarfish_unique_ids=len({r["detect_id"] for r in upstream}),source_split=sorted({r["partition"] for r in upstream}),
                local_safe_annotation_names=sorted(f.name for f in safe.iterdir() if f.is_file()))


def seam_probe(keys_at,native,geom):
    waters=json.loads((geom/"water_gshhg.geojson").read_text())["features"]
    water=prep(shape(waters[0]["geometry"]))
    paths={p.stem.split("_")[-2]:p for p in native.glob("*-vh-*_rescaled.npy")}
    allowed=0
    excerpt=None
    for (s,b,i,j),k in sorted(keys_at.items()):
        right=keys_at.get((s,b,i,j+1))
        if right is None:
            continue
        arrays,gs=[],[]
        for key in (k,right):
            a=np.load(paths[key],mmap_mode="r",allow_pickle=False)
            m=ET.parse(native/("DB_OPENSAR_VD_"+key+".xml")).getroot()
            g=ChipGeometry.from_metadata(m,ROOT/"engineering_local/safe_annotations",a.shape)
            arrays.append(a)
            gs.append(g)
        points=[g.geo(255.5,col) for g,col in zip(gs,(479,32))]
        samples=[int(round(g.pulse(255.5))) for g in gs]
        if not all(water.covers(Point(lon,lat)) for lat,lon in points) or samples[0]!=samples[1]:
            continue
        t=samples[0]
        if not all(32<=t<len(a)-32 for a in arrays):
            continue
        allowed+=1
        if excerpt is None:
            parts=[arrays[0][t-32:t+32,-32:],arrays[1][t-32:t+32,:32]]
            if not all(np.iscomplexobj(p) and np.isfinite(p).all() and np.any(np.abs(p)>0) for p in parts):
                raise ValueError("Expected finite measured nonzero complex aperture data")
            excerpt=dict(native_shape_each=list(parts[0].shape),real_imaginary_signal=True,
                         nonzero_count_each=[int(np.count_nonzero(p)) for p in parts],
                         selection="first horizontally adjacent released pair in swath/burst/grid order, both inner probes on GSHHG searchable sea; no ship label or detector score")
    return dict(water_inner_probes_common_pulse_pairs=allowed,first_local_measurement=excerpt)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        public=dict(zip(DAYS,pool.map(catalog,DAYS)))
    results={day:dict(access=public[day],sampling=geometry(day)) for day in DAYS}
    (HERE/"observed.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    for day,row in results.items():
        print(day,row["sampling"],flush=True)

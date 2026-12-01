"""Anonymous inventory and one small measured local range-Doppler check from baseline echo only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlencode

import numpy as np
import requests
from scipy.signal import fftconvolve
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union
import zstandard

from coverage import HERE,projected_km2,rings

HF="https://huggingface.co"
BUCKET="ESA-philab/RFInject-v1-L0"
RESOLVE=HF+"/buckets/"+BUCKET+"/resolve/"
TREE=HF+"/api/buckets/"+BUCKET+"/tree/"
CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
GPS_EPOCH=datetime(1980,1,6,tzinfo=timezone.utc)
LOCAL=threading.local()


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def fetch(url,path,byte_range=None):
    if path.exists():
        return path.read_bytes()
    if not hasattr(LOCAL,"session"):
        class Public(requests.Session):
            def rebuild_auth(self,r,resp):
                r.headers.pop("Authorization",None)
        sess=Public();sess.auth=lambda r:r
        LOCAL.session=sess
    for j in range(4):
        try:
            headers={"Accept-Encoding":"identity"}
            if byte_range:
                headers["Range"]=f"bytes={byte_range[0]}-{byte_range[1]}"
            r=LOCAL.session.get(url,headers=headers,timeout=(15,45))
            r.raise_for_status()
            if byte_range:
                m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
                assert r.status_code==206 and m and tuple(map(int,m.groups()[:2]))==byte_range
            content=r.content
            path.write_bytes(content)
            return content
        except (requests.RequestException,AssertionError):
            if j==3:
                raise
            time.sleep(.4*(j+1))


def utc(p):
    return GPS_EPOCH+timedelta(seconds=p["coarse_time"]+p["fine_time"]-18)


def shape_info(obj):
    assert obj["node_type"]=="array" and obj["zarr_format"]==3 and obj["data_type"]=="complex64"
    assert [c["name"] for c in obj["codecs"]]==["bytes","zstd"]
    assert obj["codecs"][0]["configuration"]["endian"]=="little"
    return obj["shape"],obj["chunk_grid"]["configuration"]["chunk_shape"]


def roots(product,cache):
    c=cache/product
    c.mkdir(exist_ok=True)
    attrs=json.loads(fetch(RESOLVE+product+"/zarr.json",c/"root.json"))["attributes"]
    tree=json.loads(fetch(TREE+product+"?recursive=false&limit=1000",c/"tree.json"))
    ids=sorted(int(r["path"].split("/")[-1][6:]) for r in tree if r["type"]=="directory" and r["path"].split("/")[-1].startswith("burst_"))
    assert ids==list(range(len(ids))) and len(ids)>1
    variables=json.loads(fetch(TREE+product+"/burst_0?recursive=false&limit=100",c/"fields.json"))
    dirs=[e["path"].split("/")[-1] for e in variables if e["type"]=="directory"]
    assert "echo" in dirs
    token=product[:-5].split("-")
    assert all(x.upper() in attrs["l0_name"].upper() for x in (token[0],token[5],token[6],token[7],token[8]))
    return dict(product=product,l0=attrs["l0_name"],bursts=len(ids),ephemeris_rows=len(attrs["ephemeris"]),
                data_children=dirs,polarization=token[4].upper())


def header(product,i,cache):
    base=RESOLVE+product+f"/burst_{i}/"
    c=cache/product
    desc=json.loads(fetch(base+"echo/zarr.json",c/f"shape{i}.json"))
    shp,ch=shape_info(desc)
    b=fetch(base+"zarr.json?instrument_prefix=8192",c/f"prefix{i}.bin",(0,8191)).decode("utf8")
    start=b.index("{",b.index("[",b.index('"metadata"')))
    first,_=json.JSONDecoder().raw_decode(b,start)
    assert first["signal_type_name"]=="echo" and first["sync_marker_valid"] and not first["error_flag"]
    assert first["samples_per_line"]==shp[1] and first["swath_number"] in (10,11,12)
    mark=utc(first)
    return dict(i=i,shape=shp,ch=ch,first=mark,last_estimate=mark+timedelta(seconds=(shp[0]-1)*first["pri"]),
                swath="IW"+str(first["swath_number"]-9),packet=first)


def inventory(project,data,cache):
    coverage=read(HERE/"coverage.json")["intersecting_products"]
    with (project/"independent_pass_inventory/inventory.csv").open(encoding="utf8") as table:
        rows=list(csv.DictReader(table))
    products=[]
    for q in coverage:
        name,=[r["official_echo_collection"] for r in rows if r["date_utc"]==q["day"] and r["polarization"]==q["polarization"]]
        products.append(name)
    with ThreadPoolExecutor(4) as ex:
        metas=list(ex.map(lambda name:roots(name,cache),products))
    jobs=[(v["product"],i) for v in metas for i in range(v["bursts"])]
    by={p:[] for p in products}
    with ThreadPoolExecutor(14) as ex:
        for (p,i),h in zip(jobs,ex.map(lambda job:header(*job,cache),jobs)):
            by[p].append(h)
    summary=[]
    for q,m in zip(coverage,metas):
        p=m["product"];hs=by[p]
        assert all(h["first"]<k["first"] for h,k in zip(hs,hs[1:]))
        last_index=hs[-1]["i"]
        end_packets=json.loads(fetch(RESOLVE+p+f"/burst_{last_index}/zarr.json",cache/p/f"all_packets_{last_index}.json"))["attributes"]["metadata"]
        assert len(end_packets)==hs[-1]["shape"][0] and all(h["signal_type_name"]=="echo" for h in end_packets)
        groups={}
        for sw in sorted({h["swath"] for h in hs}):
            a=[h for h in hs if h["swath"]==sw]
            groups[sw]=dict(bursts=len(a),slow_pulses_minmax=[min(h["shape"][0] for h in a),max(h["shape"][0] for h in a)],
                            fast_samples=sorted({h["shape"][1] for h in a}))
        summary.append(dict(**m,day=q["day"],valid_baseline_variable="echo",complex_dtype="complex64",
                            product_norwegian_water_overlap_km2=q["zone_overlap_km2"]["norway"],swaths=groups,
                            group_indices=[0,len(hs)-1],first_measured_pulse_utc=hs[0]["first"].isoformat(),
                            last_group_first_measured_pulse_utc=hs[-1]["first"].isoformat(),
                            last_estimated_pulse_utc=hs[-1]["last_estimate"].isoformat(),
                            last_measured_pulse_utc=utc(end_packets[-1]).isoformat(),
                            last_estimation_residual_s=(utc(end_packets[-1])-hs[-1]["last_estimate"]).total_seconds(),
                            baseline_grid_dimensions_verified=len(hs)))
    preferred=max((x for x in summary if x["polarization"]=="VH"),key=lambda a:a["product_norwegian_water_overlap_km2"])
    return summary,preferred,by


def catalogue_matches(product,hs,cache,ocean):
    start=hs[0]["first"]-timedelta(seconds=8)
    end=hs[-1]["last_estimate"]+timedelta(seconds=8)
    query={"collection_concept_id":"C2709161906-ASF","temporal":start.strftime("%Y-%m-%dT%H:%M:%SZ")+","+end.strftime("%Y-%m-%dT%H:%M:%SZ"),"page_size":200}
    local=cache/product
    rows=json.loads(fetch(CMR+"?"+urlencode(query),local/"cmr_focused.json"))["feed"]["entry"]
    orbit,take=product[:-5].upper().split("-")[-2:]
    wanted="_"+orbit+"_"+take+"_"
    polarization=product.split("-")[4].upper()
    nasa={}
    for row in rows:
        urls=[x.get("href","") for x in row["links"] if "sentinel1-burst.asf.alaska.edu/" in x.get("href","") and wanted in x.get("href","") and x["href"].endswith(".xml")]
        if "_"+polarization+"_" not in row["title"] or not urls:
            continue
        paths=[]
        for poly in row["polygons"]:
            for text in poly:
                vals=np.fromstring(text,sep=" ").reshape(-1,2)
                paths.append(vals[:,::-1])
        geom=rings(paths)
        parent=urls[0].split("/")[-4]+".SAFE"
        ident=row["title"].split("_")
        nasa[parent,ident[2],int(ident[1])]=(row["title"],geom)
    assert nasa, "No focused catalogue match to RAW satellite/orbit/datatake/polarization."
    def cdse_query(parent):
        sel=urlencode({"$filter":"ParentProductName eq '"+parent+"'","$top":100})
        doc=json.loads(fetch("https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts?"+sel,local/(parent+"_cdse.json")))
        assert not doc.get("@odata.nextLink")
        return doc["value"]
    out=[]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for records in ex.map(cdse_query,sorted({k[0] for k in nasa})):
            for row in records:
                key=row["ParentProductName"],row["SwathIdentifier"],row["BurstId"]
                if key not in nasa or row["PolarisationChannels"]!=polarization:
                    continue
                assert row["DatatakeID"]==int(take,16)
                name,geom=nasa[key]
                eu=make_valid(shape(row["GeoFootprint"]))
                iou=geom.intersection(eu).area/geom.union(eu).area
                assert iou>.999
                times=[datetime.fromisoformat(row["ContentDate"][k].replace("Z","+00:00")) for k in ("Start","End")]
                out.append((name,key[1],*times,projected_km2(geom.intersection(ocean)),projected_km2(geom),geom,iou))
    matched=[]
    for h in hs:
        mid=h["first"]+(h["last_estimate"]-h["first"])/2
        candidates=[x for x in out if x[1]==h["swath"] and min(x[3],h["last_estimate"])>max(x[2],h["first"])]
        if candidates:
            a=min(candidates,key=lambda x:abs((x[2]+(x[3]-x[2])/2-mid).total_seconds()))
            matched.append((h,a,len(candidates)))
    repeats=Counter(v[1][0] for v in matched)
    resolved=[v for v in matched if v[2]==1 and repeats[v[1][0]]==1]
    return resolved,len(matched)


def match_bursts(product,hs,data,cache):
    local=cache/product
    zone=[j for j in read(data/HERE.name/"zones.geojson")["features"] if j["properties"]["mrgid"]==5686]
    sea=read(data/"independent_pass_inventory/catalog_cache/ocean.json")["features"]
    norway=unary_union([make_valid(shape(x["geometry"])) for x in zone])
    ocean=unary_union([make_valid(shape(x["geometry"])).intersection(norway) for x in sea])
    resolved,matched_count=catalogue_matches(product,hs,cache,ocean)
    write(local/"matched_local.geojson",dict(type="FeatureCollection",features=[dict(type="Feature",
          geometry=a[6].__geo_interface__,properties=dict(index=h["i"],swath=h["swath"],focused_id=a[0],
              first_measured_utc=h["first"].isoformat(),last_estimated_utc=h["last_estimate"].isoformat(),
              norwegian_water_km2=a[4],footprint_km2=a[5],official_time_overlap_candidates=n))
          for h,a,n in resolved]))
    # Prefer measured bursts with almost entirely maritime focused support, and at
    # least 95% of their own subswath's median normal pulse count.
    options=[(h,a,n) for h,a,n in resolved if a[4]/a[5]>.99 and h["shape"][0]>=.95*np.median([v["shape"][0] for v in hs if v["swath"]==h["swath"]])]
    n_normal=len(options)
    if not options:
        options=[v for v in resolved if v[1][4]>0]
    assert options, "No uniquely matched burst with positive catalogued Norwegian water."
    chosen=max(options,key=lambda v:(round(v[1][4],3),-v[0]["i"]))
    return chosen,dict(focused_catalog="NASA ASF Sentinel-1 burst SLC matched to Copernicus Data Space Bursts",
                       matching_collection="C2709161906-ASF",time_overlap_matches=matched_count,
                       unique_focused_bursts_matched=len(resolved),min_two_catalogue_footprint_iou=min(v[1][7] for v in resolved),
                       nominal_sea_by_group=[dict(index=h["i"],swath=h["swath"],norwegian_water_km2=round(a[4],3)) for h,a,n in resolved if a[4]>0],
                       with_positive_norwegian_water=sum(a[4]>0 for h,a,n in resolved),
                       near_full_water_and_length_eligible=n_normal)


def local_rd(product,chosen,cache,project):
    h,a,mult=chosen
    i=h["i"];rows,cols=h["shape"];cr,cc=h["ch"]
    root=RESOLVE+product+f"/burst_{i}/"
    c=cache/product
    ps=json.loads(fetch(root+"zarr.json",c/f"all_packets_{i}.json"))["attributes"]["metadata"]
    assert len(ps)==rows and abs((utc(ps[-1])-h["last_estimate"]).total_seconds())<2.e-5
    p=ps[rows//2];fs=4*37.53472224e6*{8:3/7,11:4/11,9:5/16}[p["range_decimation"]]
    chirp_len=round(fs*p["tx_pulse_length"])
    sample_rows=64;sample_cols=chirp_len+512-1
    # Place the smallest sufficient rectangle at the center of the declared array, down to chunk alignment.
    hr=(sample_rows+cr-1)//cr;hc=(sample_cols+cc-1)//cc
    r0=max(0,(rows//cr-hr)//2); c0=max(0,(cols//cc-hc)//2)
    parts=[(r0+j,c0+k) for j in range(hr) for k in range(hc)]
    def one(ij):
        y,x=ij
        content=fetch(root+f"echo/c/{y}/{x}",c/f"echo_{i}_{y}_{x}.bin")
        unpack=zstandard.ZstdDecompressor().decompress(content,max_output_size=cr*cc*8)
        return np.frombuffer(unpack,dtype="<c8").reshape(cr,cc),len(content)
    raw=np.empty((hr*cr,hc*cc),np.complex64);bytes_read=0
    with ThreadPoolExecutor(max_workers=4) as ex:
        for (y,x),(z,nb) in zip(parts,ex.map(one,parts)):
            j,k=y-r0,x-c0;raw[j*cr:(j+1)*cr,k*cc:(k+1)*cc]=z;bytes_read+=nb
    assert np.isfinite(raw).all() and raw.real.any() and raw.imag.any()
    u=(len(raw)-sample_rows)//2;v=(raw.shape[1]-sample_cols)//2
    crop=raw[u:u+sample_rows,v:v+sample_cols]
    headers=ps[r0*cr+u:r0*cr+u+sample_rows]
    for key in ("swath_number","range_decimation","tx_ramp_rate","tx_pulse_start_freq","tx_pulse_length","pri","swst","rank"):
        assert all(q[key]==p[key] for q in headers)
    assert all(q["signal_type_name"]=="echo" and q["sync_marker_valid"] and not q["error_flag"] for q in headers)
    assert np.all(np.diff([q["pri_count"] for q in headers])==1)
    ticks=np.asarray([q["coarse_time"]+q["fine_time"] for q in headers])
    timing_error=float(np.max(abs(np.diff(ticks)-p["pri"])))
    assert timing_error<=1/65536
    t=np.arange(chirp_len)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t))
    replica/=np.linalg.norm(replica)
    rc=fftconvolve(crop.astype("c16"),replica[::-1].conj()[None,:],mode="valid",axes=1)
    assert rc.shape==(64,512)
    dr=max(abs(rc[y,x]-np.vdot(replica,crop[y,x:x+chirp_len])) for y in (0,7,31,63) for x in (0,127,255,511))/np.max(abs(rc))
    window=np.hanning(64)[:,None];aperture=rc*window
    rd=np.fft.fftshift(np.fft.fft(aperture,axis=0,norm="ortho"),axes=0)
    temporal=(abs(aperture)**2).sum(0)
    power=abs(rd)**2
    err=np.linalg.norm(power.sum(0)-temporal)/np.linalg.norm(temporal)
    assert np.isfinite(power).all() and power.sum()>0 and err<1.e-12 and dr<1.e-11
    bins=np.fft.fftshift(np.fft.fftfreq(64))
    dft_err=max(abs(np.dot(np.exp(-2j*np.pi*bins[k]*np.arange(64)),aperture[:,x])/8-rd[k,x])
                for k in (2,29,47) for x in (0,255,510))/np.max(abs(rd))
    assert dft_err<1.e-11
    sys.path.insert(0,str(project))
    from local_rd_input.frames import analyze
    spectra,centers=analyze(rc.astype("c8"))
    reference_power=abs(spectra[int(np.flatnonzero(centers==32)[0])])**2
    frame_err=np.linalg.norm(reference_power-power)/np.linalg.norm(power)
    assert frame_err<1.e-5
    return dict(index=i,swath=h["swath"],focused_public_id=a[0],number_of_overlapping_official_time_intervals=mult,
                focused_footprint_km2=round(a[5],3),footprint_in_norwegian_eez_and_ne_ocean_km2=round(a[4],3),
                footprint_in_water_fraction=a[4]/a[5],actual_first_last_burst_pulse_utc=[utc(ps[0]).isoformat(),utc(ps[-1]).isoformat()],
                extracted_first_last_pulse_utc=[utc(headers[0]).isoformat(),utc(headers[-1]).isoformat()],
                shape_of_publisher_echo=h["shape"],publisher_chunk_shape=h["ch"],compressed_chunks_read=len(parts),
                compressed_bytes_read=bytes_read,decoded_rect_shape=list(raw.shape),iq_dtype=str(raw.dtype),
                decoded_nonzero_fraction=float(np.count_nonzero(raw)/raw.size),iq_finite=True,
                measured_rc_input_shape=list(crop.shape),nominal_chirp_samples=chirp_len,cross_correlation_direct_relmax=float(dr),
                rd_shape=list(rd.shape),hanning_pulses=64,all_512_frequency_energy_relative_error=float(err),
                direct_selected_doppler_bin_relative_complex_error=float(dft_err),packet_spacing_max_abs_s=timing_error,
                local_training_frame_relative_power_difference=float(frame_err),
                pri_s=p["pri"],prf_hz=1/p["pri"],fast_time_rate_hz=fs,slant_spacing_m=299792458/(2*fs),
                doppler_bin_spacing_hz=1/(64*p["pri"]),physical_support="Nominal focused burst intersection; no independently geocoded per-cell RD denominator.",
                actual_scored_sea_km2=0)


def main(project,data):
    cache=data/HERE.name/"instrument_cache";cache.mkdir(parents=True,exist_ok=True)
    summary,pref,groups=inventory(project,data,cache)
    write(cache/"inventory_summary.json",summary)
    march,=[r for r in summary if r["day"]=="2024-03-11"]
    def measure(item):
        selected,cat=match_bursts(item["product"],groups[item["product"]],data,cache)
        return dict(catalog=cat,measured=local_rd(item["product"],selected,cache,project))
    with ThreadPoolExecutor(2) as ex:
        march_result,largest_result=ex.map(measure,(march,pref))
    write(HERE/"instrument.json",dict(source="https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0",
        scenes=summary,largest_overlap_date=pref["day"],measured_dates={march["day"]:march_result,pref["day"]:largest_result},
        read_artificial_arrays=False,observed_vessel_truth=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();main(a.project,a.data)

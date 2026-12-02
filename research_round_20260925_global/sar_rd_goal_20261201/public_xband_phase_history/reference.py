"""Historical NOAA point admission against the bounded common footprint. No model inputs."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import json
import sys
from zipfile import ZipFile
import struct

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape,MultiLineString
from shapely.ops import transform,unary_union
from admit import HERE,DATA,S,get,clean

ZIP="https://chs.coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_12_21.zip"
HYDRO="https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/"
PMEL="https://data.pmel.noaa.gov/pmel/erddap/tabledap/AIS2024_AIS.csv"


def archive():
    out=DATA/"AIS_2024_12_21.zip"
    if not out.exists():
        with S.get(ZIP,timeout=(15,90),stream=True) as r:
            r.raise_for_status()
            assert int(r.headers["content-length"])==330680781
            tmp=out.with_suffix(".partial")
            with tmp.open("wb") as f:
                for part in r.iter_content(1024*1024):f.write(part)
            assert tmp.stat().st_size==330680781
            tmp.replace(out)
    assert out.stat().st_size==330680781
    return out


def hydro(data,proj):
    # Official TIGER/Line area-water shapefiles use geographic NAD83. Filter polygon
    # bounding boxes before constructing topology; no inland feature names are used.
    from pyproj import CRS,Transformer
    polys=[]
    for county in ("13051","45053"):
        name="tl_2024_"+county+"_areawater"
        get(HYDRO+name+".zip",DATA/(name+".zip"))
        with ZipFile(DATA/(name+".zip")) as z:
            assert z.testzip() is None
            coord=CRS.from_wkt(z.read(name+".prj").decode())
            assert coord.to_epsg()==4269
            raw=z.read(name+".shp")
        toarea=Transformer.from_crs(coord,5070,always_xy=True).transform
        fromarea=Transformer.from_crs(5070,coord,always_xy=True).transform
        box=transform(fromarea,data).bounds
        offset=100
        while offset<len(raw):
            length=2*struct.unpack_from(">i",raw,offset+4)[0];pos=offset+8
            kind=struct.unpack_from("<i",raw,pos)[0]
            if kind==0:
                offset+=length+8;continue
            assert kind==5
            ax,ay,bx,by,np0,n=struct.unpack_from("<ddddii",raw,pos+4)
            if bx>=box[0] and ax<=box[2] and by>=box[1] and ay<=box[3]:
                ix=np.frombuffer(raw,"<i4",count=np0,offset=pos+44)
                pts=np.frombuffer(raw,"<f8",count=2*n,offset=pos+44+4*np0).reshape(-1,2)
                rings=[pts[i:j] for i,j in zip(ix,list(ix[1:])+[n])]
                geometry=shapely.build_area(MultiLineString(rings))
                polys.append(transform(toarea,shapely.make_valid(geometry)).intersection(data))
            offset+=length+8
        assert offset==len(raw)
    return unary_union(polys)


def category(code):
    if code==30:return "fishing"
    if code in (31,32,52):return "tug_towing"
    if 60<=code<=69:return "passenger"
    if 70<=code<=79:return "cargo"
    if 80<=code<=89:return "tanker"
    return "unconfirmed"


def short_transmit_bounds(metadata,start):
    directory=DATA/"umbra"
    raw=(directory/"cphd.head").read_bytes().split(b"\x0c\n")[0].decode().splitlines()
    fields=dict(line.split(" := ",1) for line in raw if " := " in line)
    xml=clean((directory/"cphd.xml").read_bytes())
    channel=xml.find("Data/Channel")
    stride=int(xml.findtext("Data/NumBytesPVP"))
    base=int(fields["PVP_BLOCK_BYTE_OFFSET"])+int(channel.findtext("PVPArrayByteOffset"))
    field=xml.find("PVP/TxTime")
    assert field.findtext("Format")=="F8" and int(field.findtext("Size"))==1
    offset=int(field.findtext("Offset"))*8
    times=[]
    for index in (start,start+63):
        begin=base+stride*index+offset
        raw,_=get(metadata["CPHD"],directory/f"short_tx_{index}.bin",(begin,begin+7))
        times.append(float(np.frombuffer(raw,dtype=">f8")[0]))
    assert 0<times[1]-times[0]<.02
    return times


def main(project,short=False,middle=False):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from pyproj import Transformer
    j=json.loads((HERE/"admission.json").read_bytes())["umbra"]
    assert j["literal_clock_eligible_for_event_matching"] and j["exact_same_core_name"]
    utc=datetime.fromisoformat(j["start_cphd_utc"].replace("Z","+00:00")).timestamp()
    assert not (short and middle)
    bounds_s=short_transmit_bounds(j,27522 if middle else 32937) if short or middle else j["cphd_transmit_seconds_from_collection_start"]
    mid=utc+np.mean(bounds_s)
    geo=shape(json.loads((DATA/"umbra/common_geometry.geojson").read_bytes()))
    proj=Transformer.from_crs(4326,5070,always_xy=True).transform
    planar=transform(proj,shapely.segmentize(geo,.0001));sea=hydro(planar,proj)
    assert sea.area>0 and sea.area<planar.area
    bounds=geo.bounds
    roi=np.array(bounds)+[-.025,-.025,.025,.025]
    tracks=defaultdict(list);counts=Counter()
    # Read the ZIP member through EOF so Python checks the original CRC. Limit data kept in memory
    # to a six-minute neighborhood inside the expanded geographic footprint.
    with ZipFile(archive()) as z:
        member,=z.infolist()
        assert member.filename=="AIS_2024_12_21.csv"
        with z.open(member) as f:
            for part in pd.read_csv(f,usecols=["MMSI","BaseDateTime","LAT","LON","VesselType"],chunksize=240000):
                counts["daily_rows"]+=len(part)
                when=part["BaseDateTime"].astype(str).between("2024-12-21T15:53:22","2024-12-21T15:59:23")
                area=part["LON"].between(roi[0],roi[2])&part["LAT"].between(roi[1],roi[3])
                use=part[when&area]
                for ident,ts,y,x,code in use[["MMSI","BaseDateTime","LAT","LON","VesselType"]].itertuples(index=False,name=None):
                    if pd.isna(ident):continue
                    t=datetime.fromisoformat(ts+"+00:00").timestamp()
                    cat=category(int(code)) if pd.notna(code) else "unconfirmed"
                    tracks[ident].append((t,(x,y),cat))
    definitions={"nearest_30s":("nearest",30),"bracket_30s":("bracket",30),"bracket_60s":("bracket",60),"bracket_120s":("bracket",120)}
    rows={k:[] for k in definitions}
    for samples in tracks.values():
        cats={s[2] for s in samples}
        if len(cats)!=1 or "unconfirmed" in cats:continue
        by=defaultdict(set)
        for t,p,cat in samples:by[t].add(p)
        if any(len(s)!=1 for s in by.values()):continue
        tt=np.array(sorted(by));xy=np.array([next(iter(by[t])) for t in tt]);i=int(np.searchsorted(tt,mid))
        for key,(mode,n) in definitions.items():
            if mode=="nearest":
                k=int(np.argmin(abs(tt-mid)))
                if abs(tt[k]-mid)>n:continue
                point=xy[k]
                offsets=(tt[k]-mid,tt[k]-mid)
            else:
                if not (0<i<len(tt)) or max(mid-tt[i-1],tt[i]-mid)>n:continue
                point=xy[i-1]+(xy[i]-xy[i-1])*(mid-tt[i-1])/(tt[i]-tt[i-1])
                offsets=(tt[i-1]-mid,tt[i]-mid)
            if geo.covers(shapely.Point(point)):
                rows[key].append((point,cat,offsets))
    sets={}
    out={}
    for name,pairs in rows.items():
        xy=np.array([p for p,c,o in pairs]).reshape(-1,2)
        cats=np.array([c for p,c,o in pairs],dtype="U16")
        out[name+"_offsets_s"]=np.array([o for p,c,o in pairs]).reshape(-1,2)
        inside=shapely.intersects_xy(sea,*proj(*xy.T))
        sets[name]=dict(common_nominal=int(len(xy)),inside_charted_water=int(inside.sum()),
                        common_nominal_by_stable_civil_group=dict(Counter(cats.tolist())),
                        charted_water_by_stable_civil_group=dict(Counter(cats[inside].tolist())))
        # Only the local anonymous interpolation and its broad class survive. Do not emit identities.
        out[name+"_ll"]=xy;out[name+"_water"]=inside;out[name+"_class"]=cats
    name="anonymous_mid_reference.npz" if middle else "anonymous_short_reference.npz" if short else "anonymous_reference.npz"
    np.savez_compressed(DATA/name,**out)
    # Check the supplementary PMEL slice independently; do not pool incomplete mirrors.
    extra={}
    for name,period in (("local_day",("00:00:00","23:59:59")),("local_four_minutes",("15:54:22","15:58:23"))):
        from urllib.parse import quote
        query=("time,Lat,Lon&time>=2024-12-21T"+period[0]+"Z&time<=2024-12-21T"+period[1]+
               "Z&Lat>=32.10&Lat<=32.16&Lon>=-81.18&Lon<=-81.11")
        r=S.get(PMEL+"?"+quote(query,safe="&,=><:-"),timeout=(15,45))
        if r.status_code==404:
            assert "no matching results" in r.text.lower();n=0
        else:
            r.raise_for_status();n=len(r.text.strip().splitlines())-2
        extra[name]=dict(status=r.status_code,rows=n)
    info=dict(archive=ZIP,original_record_source="USCG NAIS distributed by NOAA OCM",
        independent_pmel_check=extra,marinecadastre_metadata="https://www.fisheries.noaa.gov/inport/item/73064",
        notice="https://coast.noaa.gov/accessais/",license="CC0 1.0",crc32=f"{member.CRC:08x}",
        compressed_archive_bytes=archive().stat().st_size,uncompressed_member_bytes=member.file_size,
        daily_rows=counts["daily_rows"],phase_history_mid_utc=datetime.fromtimestamp(mid,datetime.fromisoformat("2024-01-01T00:00:00+00:00").tzinfo).isoformat(),
        transmit_interval_bounds_s=bounds_s,time_origin="64-vector midpoint at 50% of collection" if middle else "64-vector selected aperture midpoint" if short else "whole-collect transmit midpoint",
        common_product_area_km2=planar.area/1e6,nominal_charted_water_km2=sea.area/1e6,chart_source=HYDRO,
        chart_counties=["13051","45053"],reference_sets=sets,primary_registration="60s each side, stable civil type, interpolated at CPHD transmit midpoint. The tighter 30s-each and a nearest-only 30s diagnostic are reported separately. Source points are filtered to approximately one-minute intervals.",
        missing_reference="Unreported traffic, delayed or narrow spatial coverage, unclassified types and non-transmitting craft are unresolved; no complete inventory.",
        radar_object_labels=None,detection_precision=None)
    dest="reference_mid.json" if middle else "reference_short.json" if short else "reference.json"
    (HERE/dest).write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--short",action="store_true",help="Use the actual 64-vector acquisition midpoint")
    p.add_argument("--middle",action="store_true",help="Use the midpoint of the middle window of the five-window comparison")
    args=p.parse_args();main(args.project,args.short,args.middle)


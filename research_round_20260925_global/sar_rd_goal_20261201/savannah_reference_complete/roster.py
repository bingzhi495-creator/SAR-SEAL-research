"""Stream both the complete day and its verified prefix; privately stage unlabelled coordinates."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from hashlib import sha256
import csv
import io
import json
import sys

import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry import Point,shape
import zstandard

from archive import HERE,BASE,DATA,PREFIX,TOTAL,KNOWN,digests
sys.path.insert(0,str(HERE.parent/"savannah_repeat_search"))
import verify as geometry
from verify_reference import hydro_test,navigation_class

SOURCE=HERE.parent/"independent_us_port_reference"
FOLDER=BASE/SOURCE.name/"savannah"
RULES=("bracket30","bracket60","bracket120","direct_short_aperture","direct_whole_aperture")
SCOPES=("common_nominal","charted_water","searchable","searchable_and_charted")
read=lambda p:json.loads(p.read_bytes())


def windows():
    radar=read(SOURCE/"radar_supplement.json")
    utc=pd.Timestamp(radar["start_utc"])
    first,last=[utc+pd.to_timedelta(v,unit="s") for v in radar["tx_first_last_s"]]
    times={"full_aperture":(first,first+(last-first)/2,last)}
    specs=read(HERE.parent/"savannah_time_alignment/timing.json")["windows"]
    times.update({label:tuple(pd.Timestamp(v) for v in source["first_mid_last_utc"]) for label,source in specs.items()})
    return times,(first,last)


def read_points(path,common,clocks,full):
    lo=min(t[1].floor("s") for t in clocks.values())-pd.Timedelta(seconds=180)
    hi=max(t[1].floor("s") for t in clocks.values())+pd.Timedelta(seconds=180)
    lower,upper=[t.strftime("%Y-%m-%d %H:%M:%S") for t in (lo,hi)]
    xmin,ymin,xmax,ymax=common.bounds
    buffer=b"";header=None;frame=zstandard.ZstdDecompressor().decompressobj()
    nbytes=0;n=0
    records=[]
    first="9999";last="";in_time=0
    with path.open("rb") as stream:
        params=zstandard.get_frame_parameters(stream.read(18))
        stream.seek(0)
        for chunk in iter(lambda:stream.read(2**20),b""):
            data=frame.decompress(chunk)
            nbytes+=len(data)
            combined=buffer+data
            if b"\n" not in combined:
                buffer=combined;continue
            lines,buffer=combined.rsplit(b"\n",1)
            reader=csv.reader(io.StringIO(lines.decode("utf-8-sig")))
            if header is None:
                header=next(reader)
                i_key,i_time,i_x,i_y,i_type=[header.index(v) for v in ("mmsi","base_date_time","longitude","latitude","vessel_type")]
            for row in reader:
                n+=1
                assert len(row)==len(header)
                time=row[i_time]
                first=min(first,time);last=max(last,time)
                if time<lower or time>upper:continue
                in_time+=1
                x,y=float(row[i_x]),float(row[i_y])
                if not (xmin-.04<=x<=xmax+.04 and ymin-.04<=y<=ymax+.04):continue
                label=navigation_class(int(row[i_type])) if row[i_type] else "unconfirmed"
                records.append((row[i_key],pd.Timestamp(time,tz="UTC"),x,y,label))
    if full:
        assert frame.eof and not frame.unused_data and not buffer.strip() and nbytes==params.content_size
    else:
        assert not frame.eof and sha256(path.read_bytes()).hexdigest()==KNOWN
    assert first.startswith("2025-01-12") and last.startswith("2025-01-12")
    return records,dict(complete_rows=n,decompressed_bytes_observed=nbytes,declared_uncompressed_bytes=params.content_size,
                        frame_eof=frame.eof,source_frame_has_checksum=params.has_checksum,trailing_partial_bytes=len(buffer),
                        first_report_utc=first,last_report_utc=last,
                        union_of_time_windows_rows=in_time,padded_local_union_rows=len(records),
                        padded_local_unique_stream_keys=len({r[0] for r in records}))


def qualify(rows,times,full,common,wet,inside,label):
    first,mid,end=times
    lo=mid.floor("s")-pd.Timedelta(seconds=180);hi=mid.floor("s")+pd.Timedelta(seconds=180)
    tracks=defaultdict(set)
    for ident,when,x,y,cls in rows:
        if lo<=when<=hi:
            tracks[ident].add((when,x,y,cls))
    counts=Counter()
    per_rule={rule:{} for rule in RULES if label!="full_aperture" or rule!="direct_short_aperture"}
    for ident,track in tracks.items():
        order=sorted(track)
        kinds={row[3] for row in order}
        if not ident or len(kinds)!=1 or "unconfirmed" in kinds:
            counts["invalid_or_unconfirmed_civil_type"]+=1;continue
        if len({r[0] for r in order})!=len(order):
            counts["conflicting_location_at_same_second"]+=1;continue
        counts["stable_civil_keys"]+=1
        prev=[r for r in order if r[0]<mid]
        nex=[r for r in order if r[0]>=mid]
        for rule,output in per_rule.items():
            if rule.startswith("bracket"):
                n=int(rule[7:])
                if not prev or not nex:continue
                a,b=prev[-1],nex[0]
                dt1=(mid-a[0]).value/1.e9;dt2=(b[0]-mid).value/1.e9
                if max(dt1,dt2)>n:continue
                point=(dt2*np.array(a[1:3])+dt1*np.array(b[1:3]))/(dt1+dt2)
            else:
                lower,upper=full if rule=="direct_whole_aperture" else (first,end)
                direct=[r for r in order if lower<=r[0]<=upper]
                if not direct:continue
                p=min(direct,key=lambda r:abs((r[0]-mid).value))
                point=np.array(p[1:3])
            if not common.covers(Point(point)):continue
            w=bool(wet(*point));g=bool(inside(*point))
            output[ident]=(point,next(iter(kinds)),(True,w,g,w and g))
    return per_rule,dict(window_local_rows=sum(lo<=v[1]<=hi for v in rows),local_unique_keys=len(tracks),**counts)


def main():
    dest=DATA/"20250112.csv.zst";receipt=read(HERE/"archive.json")
    assert dest.stat().st_size==TOTAL and digests(dest)==(receipt["whole_sha256"],receipt["verified_whole_content_md5_base64"])
    clocks,full=windows()
    common=shape(read(FOLDER/"newark/common_geometry.geojson"))
    wet=hydro_test(common);inside,area=geometry.masks()
    pp,pinfo=read_points(PREFIX,common,clocks,False)
    ff,finfo=read_points(dest,common,clocks,True)
    assert set(pp)<=set(ff)
    checks=0;res={};anon={}
    geod=Geod(ellps="WGS84")
    previous=read(HERE.parent/"savannah_time_alignment/results.json")["windows"]
    for label,t in clocks.items():
        p,ps=qualify(pp,t,full,common,wet,inside,label)
        f,fs=qualify(ff,t,full,common,wet,inside,label)
        output={}
        for rule,table in f.items():
            by_scope={}
            for i,scope in enumerate(SCOPES):
                a={k for k,row in p[rule].items() if row[2][i]}
                b={k for k,row in table.items() if row[2][i]}
                by_scope[scope]=dict(prefix=len(a),complete=len(b),retained=len(a&b),added=len(b-a),removed=len(a-b))
                shifts=[float(geod.inv(*p[rule][k][0],*table[k][0])[2]) for k in a&b]
                by_scope[scope]["retained_locations_different"]=sum(not np.array_equal(p[rule][k][0],table[k][0]) for k in a&b)
                by_scope[scope]["retained_max_displacement_m"]=max(shifts,default=None)
                if scope=="searchable":
                    by_scope[scope]["complete_civil_types"]=dict(Counter(table[k][1] for k in b))
                    pts=np.array([table[k][0] for k in sorted(b)]).reshape(-1,2)
                    # Query points only, no original identifiers or tracks in private reference array.
                    anon[label+"__"+rule]=pts
                    if label!="full_aperture":
                        assert len(a)==previous[label][rule]["searchable"];checks+=1
            output[rule]=by_scope
        res[label]=dict(prefix_selection=ps,complete_selection=fs,reference_by_rule=output)
    np.savez_compressed(DATA/"anonymous_complete_searchable.npz",**anon)
    answer=dict(source=receipt["source"],partial_prefix=pinfo,complete_day=finfo,earlier_scope_checks=checks,
                old_prefix_rows_subset_of_complete=True,water_measurement=area,
                nominal_common_km2=read(SOURCE/"radar_supplement.json")["area_km2"]["intersection"],
                nominal_charted_water_km2=read(SOURCE/"references.json")["nominal_charted_water_km2"],
                windows=res,all_vessels_censused=False)
    (HERE/"counts.json").write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":main()


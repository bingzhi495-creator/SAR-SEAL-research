"""Validate a single preselected archival civilian harbor collect and publish only counts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import argparse
import json
from pathlib import Path
import re
import struct
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from shapely.geometry import Point, box, shape
from archives import PublicSession, fetch, write_atomic

PORTS = {
    "Los Angeles and Long Beach": (-118.30,33.70,-118.13,33.805),
    "New York and New Jersey": (-74.24,40.60,-74.08,40.72),
    "Savannah": (-81.19,32.07,-81.10,32.15),
    "Baltimore": (-76.62,39.20,-76.50,39.30),
    "Houston": (-95.09,29.59,-94.93,29.73),
    "Oakland": (-122.36,37.77,-122.28,37.83),
    "Seattle": (-122.38,47.56,-122.33,47.62),
    "New Orleans": (-90.09,29.92,-90.03,29.96),
}
DAY_URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2024/AIS_2024_08_09.zip"

def dt(value):
    return datetime.fromisoformat(value[:26].rstrip("Z")).replace(tzinfo=None)

def chosen(cache):
    counts = Counter()
    eligible = []
    for f in sorted((cache/"capella_catalog").glob("*.json")):
        item=json.loads(f.read_bytes())
        if item.get("type")!="Feature" or item["properties"]["datetime"][:10]>"2025-12-31":
            continue
        foot=shape(item["geometry"])
        for port, coords in PORTS.items():
            support=foot.intersection(box(*coords))
            if support.area>0:
                counts[port]+=1
                eligible.append((item["properties"]["datetime"], item["id"], port, item, support))
    _, _, name, item, support=min(eligible,key=lambda t:t[:3])
    assert name=="Savannah" and item["properties"]["datetime"].startswith("2024-08-09")
    return item, support, counts

def channel(item):
    hh=item["assets"]["HH"]["href"]
    hhgeo=hh.replace("_CPHD_", "_GEO_").replace(".cphd", "_extended.json")
    sicd=hh.replace("_CPHD_", "_SICD_").replace(".cphd", ".ntf")
    header=fetch(hh,0,1023)
    assert header.startswith(b"CPHD/1.1.0\n")
    head={k.decode():int(v) for k,v in re.findall(rb"^([A-Z_]+) := (\d+)$",header,re.M)}
    start=head["XML_BLOCK_BYTE_OFFSET"]
    root=ET.fromstring(fetch(hh,start,start+head["XML_BLOCK_SIZE"]-1))
    def val(path):
        return root.findtext("/".join("{*}"+p for p in path.split("/")))
    n=int(val("Data/Channel/NumVectors"))
    m=int(val("Data/Channel/NumSamples"))
    pvp_len=int(val("Data/NumBytesPVP"))
    assert val("Data/SignalArrayFormat")=="CI4" and val("Global/DomainType")=="FX"
    assert val("PVP/TxTime/Format")==val("PVP/RcvTime/Format")=="F8"
    assert head["SIGNAL_BLOCK_SIZE"]==n*m*4 and head["PVP_BLOCK_SIZE"]==n*pvp_len
    pbase=head["PVP_BLOCK_BYTE_OFFSET"]+int(val("Data/Channel/PVPArrayByteOffset"))
    sbase=head["SIGNAL_BLOCK_BYTE_OFFSET"]+int(val("Data/Channel/SignalArrayByteOffset"))
    def read_vector(i):
        off=pbase+i*pvp_len
        pv=fetch(hh,off,off+pvp_len-1)
        tx,rx=[struct.unpack_from(">d",pv,8*int(val("PVP/"+field+"/Offset")))[0]
               for field in ("TxTime","RcvTime")]
        off=sbase+4*(i*m+(m-128)//2)
        sample=np.frombuffer(fetch(hh,off,off+4*128-1),dtype=">i2").reshape(-1,2)
        return tx,rx,int(np.any(sample!=0,axis=1).sum())
    with ThreadPoolExecutor(3) as pool:
        samples=list(pool.map(read_vector,[0,n//2,n-1]))
    base=dt(val("Global/Timeline/CollectionStart"))
    ph=(base+timedelta(seconds=samples[0][0]),base+timedelta(seconds=samples[-1][0]))
    mid=base+timedelta(seconds=samples[1][0])
    ts=(dt(item["properties"]["start_datetime"]),dt(item["properties"]["end_datetime"]))
    geo=json.loads(fetch(hhgeo))["collect"]
    end_xml=fetch(sicd,last=65536)
    sicd_start=dt(re.search(rb"<CollectStart>([^<]+)</CollectStart>",end_xml)[1].decode())
    sicd_duration=float(re.search(rb"<CollectDuration>([^<]+)</CollectDuration>",end_xml)[1])
    g0,g1=(dt(geo["start_timestamp"]),dt(geo["stop_timestamp"]))
    stat=dict(format=val("Data/SignalArrayFormat"),domain=val("Global/DomainType"),
              signal_shape_vectors_samples=[n,m],signal_bytes=head["SIGNAL_BLOCK_SIZE"],
              full_vectors_sampled=0,partial_vectors_sampled=3,complex_pairs_read=384,
              nonzero_complex_pairs=sum(row[2] for row in samples),
              valid_increasing_Tx_clock=samples[0][0]<samples[1][0]<samples[2][0],
              all_three_Rcv_after_Tx=all(rx>tx for tx,rx,_ in samples),
              pulse_clock_span_s=samples[2][0]-samples[0][0],
              PVP_minus_STAC_start_s=(ph[0]-ts[0]).total_seconds(),
              PVP_minus_STAC_end_s=(ph[1]-ts[1]).total_seconds(),
              companion_SICD_minus_STAC_start_s=(sicd_start-ts[0]).total_seconds(),
              companion_SICD_minus_STAC_end_s=((sicd_start+timedelta(seconds=sicd_duration))-ts[1]).total_seconds(),
              companion_GEO_minus_STAC_start_s=(g0-ts[0]).total_seconds(),
              companion_GEO_minus_STAC_end_s=(g1-ts[1]).total_seconds())
    return stat, [(ts[0],ts[1],dt(item["properties"]["datetime"])),(ph[0],ph[1],mid)]

def dayfile(cache):
    path=cache/"NOAA_day.zip"
    if not path.exists():
        tmp=path.with_suffix(".part")
        with PublicSession() as ses, ses.get(DAY_URL,stream=True,timeout=(12,90)) as r:
            r.raise_for_status()
            with tmp.open("wb") as out:
                for block in r.iter_content(1<<20):out.write(block)
            assert tmp.stat().st_size==int(r.headers["Content-Length"])
        tmp.replace(path)
    return path

def civil_records(path,support,clocks):
    ids=["MMSI","BaseDateTime","LAT","LON","VesselType"]
    x0,y0,x1,y1=support.bounds
    lower=(min(a for a,b,c in clocks)-timedelta(minutes=3)).isoformat()
    upper=(max(b for a,b,c in clocks)+timedelta(minutes=3)).isoformat()
    retained=[]
    count=0
    civil_port_rows=0
    civil_inside_rows=0
    all_inside_rows=0
    port_window_bounds=PORTS["Savannah"]
    # This independent seven-minute reception check is broader than both clock windows.
    q0,q1="2024-08-09T05:27:00","2024-08-09T05:34:00"
    with zipfile.ZipFile(path) as z:
        member,=[f for f in z.infolist() if f.filename.lower().endswith(".csv")]
        with z.open(member) as f:
            for part in pd.read_csv(f,usecols=ids,chunksize=250000,low_memory=False):
                count+=len(part)
                civil=part.VesselType.between(60,89)|part.VesselType.isin([30,52])
                valid=part.MMSI.between(100000000,999999999)&civil
                px0,py0,px1,py1=port_window_bounds
                check=part[part.BaseDateTime.between(q0,q1)&part.LON.between(px0,px1)&part.LAT.between(py0,py1)]
                check_civil=valid.loc[check.index]
                civil_port_rows+=int(check_civil.sum())
                for ix,row in check.iterrows():
                    if support.covers(Point(row.LON,row.LAT)):
                        all_inside_rows+=1
                        civil_inside_rows+=int(check_civil.loc[ix])
                keep=valid&part.BaseDateTime.between(lower,upper)&part.LON.between(x0,x1)&part.LAT.between(y0,y1)
                kept=part.loc[keep]
                if not kept.empty:
                    retained.append(kept.loc[[support.covers(Point(r.LON,r.LAT)) for r in kept.itertuples()]])
    data=pd.concat(retained,ignore_index=True) if retained else pd.DataFrame(columns=ids)
    data["Time"]=pd.to_datetime(data.BaseDateTime)
    return count,data,dict(wider_port_civil_reports_in_seven_minutes=civil_port_rows,
                           within_selected_product_and_port_all_reports_in_seven_minutes=all_inside_rows,
                           within_selected_product_and_port_civil_reports_in_seven_minutes=civil_inside_rows)

def census(data,clock,support):
    start,end,mid=clock
    during=set(data.loc[data.Time.between(start,end),"MMSI"])
    near=set(data.loc[(data.Time-mid).abs()<=pd.Timedelta(seconds=30),"MMSI"])
    both={}
    for gap in (30,60,120):
        ids=set()
        for k,g in data.groupby("MMSI"):
            before=g[(g.Time<=mid)&(g.Time>=mid-timedelta(seconds=gap))].sort_values("Time")
            after=g[(g.Time>=mid)&(g.Time<=mid+timedelta(seconds=gap))].sort_values("Time")
            if before.empty or after.empty:continue
            a,b=before.iloc[-1],after.iloc[0]
            if a.Time==b.Time:continue
            f=(mid-a.Time)/(b.Time-a.Time)
            if support.covers(Point(a.LON+f*(b.LON-a.LON),a.LAT+f*(b.LAT-a.LAT))):ids.add(k)
        both[gap]=ids
    return dict(with_report_inside_aperture=len(during),at_least_one_report_within_30s=len(near),
                both_sides_within_30s=len(both[30]),both_sides_within_60s=len(both[60]),both_sides_within_120s=len(both[120])),(during,near,both[30],both[60])

def run(cache,output):
    item,support,ports=chosen(cache)
    physics,clocks=channel(item)
    rows,data,reception=civil_records(dayfile(cache),support,clocks)
    counts=[census(data,c,support) for c in clocks]
    paired=[len(a&b) for a,b in zip(counts[0][1],counts[1][1])]
    common_start=max(v[0] for v in clocks);common_end=min(v[1] for v in clocks)
    joint=data.Time.between(common_start,common_end)
    report=dict(selection="earliest intersecting product by STAC UTC over eight predeclared commercial harbor rectangles through 2025",
                number_of_screening_boxes=len(PORTS),selected_port="Savannah",selected_day="2024-08-09",
                historical_preselected_items_by_port=dict(ports),selected_product_id=item["id"],
                phase_history=physics,NOAA_rows_scanned=rows,reception_check=reception,
                reference_counts_STAC=counts[0][0],reference_counts_unadjusted_PVP=counts[1][0],
                common_clock_vessel_counts=dict(inside_both_apertures_possibly_distinct_reports=paired[0],within_30s_of_both=paired[1],
                    strict_bracketing_at_both=paired[2],sensitivity_bracketing_60s_at_both=paired[3],
                    exact_same_report_in_both_apertures=int(data.loc[joint,"MMSI"].nunique()),
                    overlapping_aperture_seconds=max(0.,(common_end-common_start).total_seconds())),
                nominal_catalogue_footprint_only=True,radar_to_point_pixel_registration=False,scored_detection=False)
    write_atomic(output/"historical_harbor.json",(json.dumps(report,indent=2)+"\n").encode())

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();run(a.cache.resolve(),a.output.resolve())

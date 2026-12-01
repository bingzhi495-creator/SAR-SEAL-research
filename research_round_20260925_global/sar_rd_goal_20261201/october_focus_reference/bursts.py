"""Match historical VV focused-burst identifiers and footprints in independent archives."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import argparse
import shutil
from urllib.parse import urlencode
import numpy as np
from shapely.geometry import Polygon,shape
from shapely.ops import transform,unary_union
import sys

from grd import HERE,LOCAL,START,STOP,TAKE,RAW,clock,read,save

CMR="https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE="https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts"
ZARR="s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr"
UTC_S0=datetime(1980,1,6,tzinfo=timezone.utc)-timedelta(seconds=18)


def utc(epoch):return datetime.fromtimestamp(epoch,timezone.utc).isoformat(timespec="microseconds")


def catalogue(cmr_source):
    p=LOCAL/"cmr_focused_bursts.json"
    if not p.exists() and cmr_source is not None:
        shutil.copyfile(cmr_source,p)
    url=CMR+"?"+urlencode(dict(collection_concept_id="C2709161906-ASF",temporal="2024-10-26T05:08:29Z,2024-10-26T05:09:19Z",page_size=200))
    entries=json.loads(read(url,p))["feed"]["entry"]
    nasa={}
    parents=set()
    for row in entries:
        links=[l["href"] for l in row["links"] if l.get("href","").endswith(".xml") and
               "sentinel1-burst.asf.alaska.edu/" in l["href"]]
        if not links or "_VV_" not in row["title"]:
            continue
        parent=links[0].split("/")[-4]+".SAFE"
        if "_056269_06E3F0_" not in parent:
            continue
        swath,bid=row["title"].split("_")[2],int(row["title"].split("_")[1])
        key=parent,swath,bid
        assert key not in nasa
        latlon=np.array(list(map(float,row["polygons"][0][0].split()))).reshape(-1,2)
        nasa[key]=dict(cmr_id=row["id"],geometry=Polygon(latlon[:,::-1]),xml=links[0],
                       nasa_focused_start_utc=row["time_start"],nasa_focused_end_utc=row["time_end"])
        parents.add(parent)
    def cdse(parent):
        query=CDSE+"?"+urlencode({"$filter":"ParentProductName eq '"+parent+"'","$top":100})
        blob=json.loads(read(query,LOCAL/(parent[:-5]+"_cdse.json")))
        assert not blob.get("@odata.nextLink")
        return blob["value"]
    records=[]
    with ThreadPoolExecutor(3) as ex:
        for items in ex.map(cdse,sorted(parents)):
            for r in items:
                key=r["ParentProductName"],r["SwathIdentifier"],r["BurstId"]
                if r["PolarisationChannels"]!="VV" or key not in nasa:continue
                assert r["DatatakeID"]==TAKE and r["RelativeOrbitNumber"]==22
                assert r["OperationalMode"]=="IW"
                geom=shape(r["GeoFootprint"]);other=nasa[key]["geometry"]
                assert geom.is_valid and other.is_valid
                records.append(dict(slc_parent=key[0],swath=key[1],relative_burst_id=key[2],
                      raw_sensing_start=r["ContentDate"]["Start"],raw_sensing_end=r["ContentDate"]["End"],
                      slc_azimuth_time=r["AzimuthTime"],focused_shape=[r["LinesPerBurst"],r["SamplesPerBurst"]],
                      geometry=r["GeoFootprint"],nasa_geometry=other.__geo_interface__,
                      **{k:v for k,v in nasa[key].items() if k!="geometry"}))
    save(LOCAL/"dual_catalog.json",records)
    return records


def headers(p):
    """Read only the publisher's packet-header array, with no access to any injection dataset."""
    from json import JSONDecoder
    decoder=JSONDecoder()
    # Archive metadata can follow the packet list. Stop parsing at the closing bracket of that list.
    pending=""
    with p.open("r",encoding="utf8") as handle:
        while '"metadata"' not in pending:
            more=handle.read(2048)
            if not more:raise ValueError("Missing pulse metadata")
            pending+=more
        pending=pending[pending.index('"metadata"')+10:]
        while "[" not in pending:pending+=handle.read(2048)
        pending=pending[pending.index("[")+1:]
        first=last=None;count=0;step=0
        while True:
            pending=pending.lstrip(" \n\r\t,")
            if pending.startswith("]"):break
            try:
                row,end=decoder.raw_decode(pending)
            except ValueError:
                more=handle.read(65536)
                if not more:raise ValueError("Incomplete pulse-header list")
                pending+=more;continue
            assert row["signal_type"]==0 and row["sync_marker_valid"] and not row["error_flag"]
            if last is not None:step=max(step, int(row["pri_count"])-int(last["pri_count"]))
            if first is None:first=row
            last=row;count+=1;pending=pending[end:]
    assert first is not None and last is not None
    return first,last,count,step


def inventory(records, first_path, packet_dir, deps):
    if deps:sys.path.insert(0,str(deps))
    from pyproj import Transformer
    area=Transformer.from_crs(4326,6933,always_xy=True).transform
    raw=json.loads(first_path.read_text())
    selected=[]; ious=[];durations=[];details=[]
    for r in raw:
        g=r["index"];sw=r["swath"];t0=clock(r["first_utc"])
        p=packet_dir/f"burst_{g}_zarr.json" if packet_dir is not None else None
        t1=clock(r["nominal_last_utc"]);verified=False
        if p and p.is_file():
            first,last,n,step=headers(p)
            assert n==r["echo_shape"][0] and n==int(last["pri_count"])-int(first["pri_count"])+1 and step==1
            assert first["swath_number"]==int(sw[-1])+9 and abs(first["pri"]-r["pri_s"])<1e-12
            first_utc=UTC_S0.timestamp()+first["coarse_time"]+first["fine_time"]
            t1=UTC_S0.timestamp()+last["coarse_time"]+last["fine_time"]
            assert abs(first_utc-t0)<2e-6
            verified=True
        options=[q for q in records if q["swath"]==sw and clock(q["raw_sensing_start"])-.002<=t0<=clock(q["raw_sensing_end"])+.002]
        # Sensing and processing products can offset their timestamp by several pulse periods.
        if len(options)!=1:
            options=[q for q in records if q["swath"]==sw and min(t1,clock(q["raw_sensing_end"]))>max(t0,clock(q["raw_sensing_start"]))]
        assert len(options)==1,(g,len(options))
        q=options[0];tbegin=clock(q["raw_sensing_start"]);tend=clock(q["raw_sensing_end"])
        intersect=max(0.,min(t1,tend)-max(t0,tbegin))
        a=transform(area,shape(q["geometry"]));b=transform(area,shape(q["nasa_geometry"]))
        iou=a.intersection(b).area/a.union(b).area
        ious.append(iou);durations.append(intersect/(t1-t0))
        prop=dict(index=g,swath=sw,relative_burst_id=q["relative_burst_id"],cmr_id=q["cmr_id"],parent=q["slc_parent"],
                  raw_start=r["first_utc"],raw_end=utc(t1),raw_end_basis="last_measured_packet" if verified else "estimated_from_first_PRI_times_n_minus_one",
                  pulse_interval_s=r["pri_s"],pulse_count=r["echo_shape"][0],
                  official_sensing_start=q["raw_sensing_start"],official_sensing_end=q["raw_sensing_end"],
                  intersection_fraction_of_raw=intersect/(t1-t0),intersection_fraction_of_catalog=intersect/(tend-tbegin))
        selected.append(dict(type="Feature",geometry=q["geometry"],properties=prop))
        details.append(dict(index=g,swath=sw,cmr_id=q["cmr_id"],relative_burst_id=q["relative_burst_id"],
               first_utc=r["first_utc"],last_utc=utc(t1),end_basis=prop["raw_end_basis"],slc_parent=q["slc_parent"],
               cross_catalogue_iou=iou,pulse_count=r["echo_shape"][0],slc_shape=q["focused_shape"],
               overlap_raw_fraction=prop["intersection_fraction_of_raw"],
               overlap_catalogue_fraction=prop["intersection_fraction_of_catalog"]))
    assert len(raw)==36 and sorted(f["properties"]["index"] for f in selected)==list(range(36))
    assert len(set((f["properties"]["relative_burst_id"],f["properties"]["swath"]) for f in selected))==36
    save(LOCAL/"matched_bursts.geojson",dict(type="FeatureCollection",features=selected))
    save(HERE/"burst_audit.json",dict(raw_product=RAW,matched_focus_bursts=len(selected),
        exact_raw_ends_checked=sum(d["end_basis"]=="last_measured_packet" for d in details),
        parents=sorted({d["slc_parent"] for d in details}),swaths={sw:sum(d["swath"]==sw for d in details) for sw in ("IW1","IW2","IW3")},
        catalog_footprint_iou_min_median_max=np.percentile(ious,[0,50,100]).tolist(),
        nominal_overlap_raw_min_median_max=np.percentile(durations,[0,50,100]).tolist(),groups=details))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmr-cache",type=Path)
    p.add_argument("--first-headers",required=True,type=Path)
    p.add_argument("--packet-dir",type=Path)
    p.add_argument("--pyproj-dir",type=Path)
    a=p.parse_args()
    records=catalogue(a.cmr_cache);inventory(records,a.first_headers,a.packet_dir,a.pyproj_dir)

"""Determine which public scene fields independently describe the instantaneous beam."""
from datetime import datetime,timezone
from xml.etree import ElementTree as ET
import json
import requests
from beam import EARLIER,HERE,PRODUCT,WORK,instrument,read,write
from admit import load_scopes


def stamp(x):
    return datetime.fromisoformat(x.rstrip("Z")).replace(tzinfo=timezone.utc)


def main():
    ds=[]
    for folder in sorted(EARLIER.glob("S1A_IW_GRDH*")):
        root=ET.parse(folder/"annotation_vh.xml")
        ds.append(root)
    aux=ET.parse(next(EARLIER.glob("*_instrument.xml")))
    tags=sorted(set(v.tag for v in aux.iter() if any(t in v.tag.lower() for t in ("azim","steer","beamaddress"))))
    c=read(WORK/PRODUCT/"cmr_focused.json")["feed"]["entry"]
    _,_,matches,_,_=load_scopes()
    known=sorted(int(x.name.split("_")[-1]) for x in EARLIER.glob("ordinary_*"))
    out=[]
    for h,a,_ in matches:
        if h["i"] not in known:
            continue
        t=h["first"]+(h["last_estimate"]-h["first"])/2
        root=max(ds,key=lambda d:min((t-stamp(d.findtext(".//adsHeader/startTime"))).total_seconds(),
                               (stamp(d.findtext(".//adsHeader/stopTime"))-t).total_seconds()))
        dc=root.findall(".//dcEstimate")
        near=sorted(dc,key=lambda d:abs((stamp(d.findtext("azimuthTime"))-t).total_seconds()))[:1][0]
        times=[stamp(near.findtext(k)) for k in ("fineDceAzimuthStartTime","fineDceAzimuthStopTime")]
        ap=root.findall(".//antennaPatternList/antennaPattern")
        record,=[v for v in c if v["title"]==a[0]]
        url,=[x["href"] for x in record["links"] if "sentinel1-burst.asf.alaska.edu" in x.get("href","") and x["href"].endswith(".xml")]
        with requests.Session() as session:
            session.auth=lambda req:req
            with session.get(url,allow_redirects=False,headers={"Range":"bytes=0-511"},stream=True,timeout=20) as q:
                status=q.status_code;login=q.headers.get("Location","").startswith("https://auth.asf.alaska.edu/loginservice/")
        out.append(dict(swath=h["swath"],public_burst_annotation_uri=url,anonymous_probe_http_status=status,
                  requests_authentication=login,redirect_not_followed=True,actual_native_span_s=(h["last_estimate"]-h["first"]).total_seconds(),
                  focused_dc_records=len(dc),grd_burst_count=int(root.find(".//swathTiming/burstList").attrib["count"]),
                  dc_estimates_labeled_with_subswath=sum(v.find("swath") is not None for v in dc),
                  nearest_dc_timestamp_absolute_delta_s=abs((stamp(near.findtext("azimuthTime"))-t).total_seconds()),
                  duration_of_nearest_fine_dc_window_s=(times[1]-times[0]).total_seconds(),
                  antenna_pattern_fields=sorted(set(k.tag for v in ap for k in v))))
    write(HERE/"annotation.json",dict(groups=out,official_instrument_tags_matching_azimuth_steering=tags,
           packet_standard="https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf",
           algorithm_standard="https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf",
           measured_absolute_instantaneous_beam_pointing=None))


if __name__=="__main__":
    main()

"""Bind Finnish S1B VV / IW1 timing to official same-datatake GRD, precise orbit, and AUX_INS."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from pathlib import Path
import hashlib
import re
import sys
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import brentq
from select_area import HERE,SOURCE,read,write
from instrument import fetch
from echo import EPOCH,FS

ROOT=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
DATA=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201")
CACHE=DATA/HERE.name/"private"
S3="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
BASE="GRD/2021/9/22/IW/DV/"
sys.path.insert(0,str(ROOT/"october_focus_reference"))
from metadata_binding import verified_xml
sys.path.insert(0,str(ROOT/"october_independent_pass"))
import geometry as geo


def setup_helpers():
    geo.CACHE=CACHE
    geo.EPOCH=EPOCH


def annotation_files():
    query=urlencode({"list-type":2,"prefix":BASE+"S1B_IW_GRDH_1SDV_20210922T15","delimiter":"/"})
    doc=ET.fromstring(fetch(S3+"?"+query,CACHE/"listing_grd.xml"))
    assert doc.findtext("{*}IsTruncated")=="false"
    names=[v.text.split("/")[-2] for v in doc.findall("{*}CommonPrefixes/{*}Prefix")]
    names=[n for n in names if "_028813_03704F_" in n and n.split("_")[4]<"20210922T155016" and n.split("_")[5]>"20210922T154935"]
    assert names
    def get(name):
        folder=CACHE/"official_xml"/name;folder.mkdir(parents=True,exist_ok=True)
        for path,remote,root in (("annotation_vv.xml","annotation/iw-vv.xml","product"),("manifest.safe","manifest.safe","XFDU")):
            dest=folder/path;receipt=folder/(path+".json")
            if not (dest.exists() and receipt.exists()):
                _,rec=verified_xml(S3+BASE+name+"/"+remote,dest,root)
                write(receipt,rec)
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==read(receipt)["sha256"]
        xml=folder/"annotation_vv.xml";hdr=ET.parse(xml).find(".//adsHeader")
        assert hdr.findtext("missionId")=="S1B" and hdr.findtext("polarisation")=="VV" and hdr.findtext("mode")=="IW"
        assert int(hdr.findtext("absoluteOrbitNumber"))==28813
        return xml
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(get,sorted(names)))


def orbit():
    setup_helpers()
    root="https://s1-orbits.s3.us-west-2.amazonaws.com/"
    candidates=[]
    for month in ("202109","202110"):
        query=urlencode({"list-type":2,"prefix":"AUX_POEORB/S1B_OPER_AUX_POEORB_OPOD_"+month})
        doc=ET.fromstring(fetch(root+"?"+query,CACHE/("orbit_"+month+".xml")))
        assert doc.findtext("{*}IsTruncated")=="false"
        for entry in doc.findall("{*}Contents/{*}Key"):
            m=re.search(r"_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF$",entry.text)
            if not m:continue
            start,end=[datetime.strptime(v,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for v in m.groups()]
            if start<EPOCH-timedelta(minutes=3) and end>EPOCH+timedelta(minutes=3):
                candidates.append(entry.text)
    key=sorted(candidates)[-1]
    name=Path(key).name;path=CACHE/name
    fetch(root+key,path)
    orbit_doc=ET.parse(path)
    assert orbit_doc.findtext(".//File_Type")=="AUX_POEORB"
    mission=orbit_doc.findtext(".//Mission","").replace("-","").replace(" ","").upper()
    assert mission=="SENTINEL1B"
    return name,geo.read_orbit(path)


def prescription(packets,xml):
    setup_helpers()
    doc=ET.parse(xml);p=packets[0]
    assert all(q["swath_number"]==10 and q["range_decimation"]==8 and q["rank"]==p["rank"] and q["pri"]==p["pri"] for q in packets)
    names=set(re.findall(r"S1B_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",(xml.parent/"manifest.safe").read_text(encoding="utf8")))
    name,=names
    instr=geo.auxiliary(name)
    cal,=[v for v in instr.iter("internalCalibrationParams") if v.findtext("swath")=="IW1" and v.findtext("polarisation")=="VV"]
    replica,=[v for v in doc.findall(".//replicaInformation") if v.findtext("swath")=="IW1"]
    assert replica.findtext("referenceReplica/chirpSource")=="Nominal"
    dl=[v for v in doc.findall(".//downlinkInformation") if v.findtext("swath")=="IW1"]
    assert dl and all(abs(float(v.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))-FS)<1.e-4
        and abs(float(v.findtext("downlinkValues/pri"))-p["pri"])<1.e-12 and int(v.findtext("downlinkValues/rank"))==p["rank"] for v in dl)
    suppression=float(instr.findtext(".//deltaTSuppr"));delay=float(replica.findtext("referenceReplica/timeDelay"))
    bias=float(cal.findtext("swstBias"));fc=float(doc.findtext(".//radarFrequency"))
    assert 5.e9<fc<6.e9
    return dict(fs=FS,carrier_hz=fc,instrument_model=name,reference_replica_time_delay_s=delay,polar_swst_bias_s=bias,
        delta_suppression_s=suppression,physical_range_origin_s=p["rank"]*p["pri"]+p["swst"]+suppression-delay-bias)


def ground_checks(xmls,orb):
    from pyproj import Transformer
    ecef=Transformer.from_crs(4979,4978,always_xy=True)
    times=[];ranges=[];states=[]
    for xml in xmls:
        doc=ET.parse(xml)
        for v in doc.findall(".//orbitList/orbit"):
            t=(geo.iso(v.findtext("time"))-EPOCH).total_seconds()
            if abs(t)<=100:
                xyz=[float(v.findtext("position/"+k)) for k in "xyz"];states.append(np.linalg.norm(orb(t)-xyz))
        for v in doc.findall(".//geolocationGridPoint"):
            t=(geo.iso(v.findtext("azimuthTime"))-EPOCH).total_seconds()
            if not 0<=t<=34:continue
            point=np.array(ecef.transform(*[float(v.findtext(k)) for k in ("longitude","latitude","height")]))
            zero=brentq(lambda u:np.dot(orb(u)-point,orb(u,1)),t-1,t+1)
            times.append((zero-t)*1000)
            ranges.append(np.linalg.norm(orb(t)-point)-299792458*float(v.findtext("slantRangeTime"))/2)
    def receipt(a):
        return dict(n=len(a),median=float(np.median(a)),abs_p95=float(np.quantile(np.abs(a),.95)),abs_max=float(np.max(np.abs(a))))
    assert len(times)>50 and len(states)>5 and receipt(ranges)["abs_p95"]<10 and receipt(times)["abs_p95"]<1
    return dict(slant_range_residual_m=receipt(ranges),zero_doppler_residual_ms=receipt(times),poe_vs_grd_states_m=receipt(states))


def main():
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(annotation_files);b=pool.submit(orbit)
        xmls=a.result();name,orb=b.result()
    rec=read(HERE/"extension.json")
    assert rec["selection"]["group"]==3 and rec["source"]==SOURCE
    packets=read(CACHE/"3/headers.json")["attributes"]["metadata"]
    recipes={x.parent.name:prescription(packets,x) for x in xmls}
    write(HERE/"geometry.json",dict(selected_group=3,platform="S1B",swath="IW1",polarization="VV",precise_orbit=name,
         grd_products=[x.parent.name for x in xmls],prescriptions_by_product=recipes,read_ship_references=False,**ground_checks(xmls,orb)))


if __name__=="__main__":
    main()

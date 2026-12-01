"""Bind the public March 2024 VH GRD annotation, orbit, and physical range origin for IW1."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import brentq
from signals import CACHE,EPOCH,HERE,ROOT,fetch,read,write

sys.path.insert(0,str(ROOT/"october_focus_reference"))
from metadata_binding import verified_xml
sys.path.insert(0,str(ROOT/"october_independent_pass"))
import geometry as october
october.CACHE=CACHE
october.EPOCH=EPOCH

S3="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/"
S3ROOT="GRD/2024/3/11/IW/DV/"


def annotations():
    pref=S3ROOT+"S1A_IW_GRDH_1SDV_20240311T154"
    result=ET.fromstring(fetch(S3+"?"+urlencode({"list-type":2,"prefix":pref,"delimiter":"/"}),CACHE/"s3products.xml"))
    assert result.findtext("{*}IsTruncated")=="false"
    products=[x.text.split("/")[-2] for x in result.findall("{*}CommonPrefixes/{*}Prefix") if "_052936_06685C_" in x.text]
    # Include parents whose sensing times intersect the RAW period, with the small
    # allowance for GRD geolocation and acquisition edges used by the existing map.
    products=[k for k in products if k.split("_")[4][:8]=="20240311" and k.split("_")[4]<"20240311T154354" and k.split("_")[5]>"20240311T154313"]
    assert products, "No matched anonymous Sentinel-1 L1C GRD acquisition."
    def get_parent(k):
        d=CACHE/"official_xml"/k;d.mkdir(parents=True,exist_ok=True)
        for key,field,tag in (("annotation_vh.xml","annotation/iw-vh.xml","product"),("manifest.safe","manifest.safe","XFDU")):
            dest=d/key;proof=d/(key+".json")
            if not (dest.is_file() and proof.is_file()):
                tree,rec=verified_xml(S3+S3ROOT+k+"/"+field,dest,tag)
                write(proof,rec)
            tree=ET.parse(dest)
            if key.startswith("annotation"):
                assert tree.findtext(".//adsHeader/polarisation")=="VH" and tree.findtext(".//adsHeader/absoluteOrbitNumber")=="52936"
        return d/"annotation_vh.xml"
    with ThreadPoolExecutor(3) as ex:
        return list(ex.map(get_parent,sorted(products)))


def orbit():
    root="https://s1-orbits.s3.us-west-2.amazonaws.com/"
    cand=[]
    for m in ("202403","202404"):
        body=fetch(root+"?"+urlencode({"list-type":2,"prefix":"AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_"+m}),CACHE/("orbitlist"+m+".xml"))
        doc=ET.fromstring(body)
        assert doc.findtext("{*}IsTruncated")=="false"
        for x in doc.findall("{*}Contents/{*}Key"):
            rx=re.search(r"_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF$",x.text)
            if rx:
                a,b=[datetime.strptime(z,"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for z in rx.groups()]
                if a<EPOCH-timedelta(minutes=3) and b>EPOCH+timedelta(minutes=3):
                    cand.append(x.text)
    assert cand
    key=sorted(cand)[-1];p=CACHE/Path(key).name
    fetch(root+key,p)
    return p.name,october.read_orbit(p)


def prescription(header,xml):
    p=header[0]
    assert all(q["range_decimation"]==8 and q["swath_number"]==10 for q in header)
    doc=ET.parse(xml)
    names=set(re.findall(r"S1A_AUX_INS_V\d{8}T\d{6}_G\d{8}T\d{6}",(xml.parent/"manifest.safe").read_text(encoding="utf8")))
    name,=names
    ins=october.auxiliary(name)
    calibration,=[r for r in ins.iter("internalCalibrationParams") if r.findtext("swath")=="IW1" and r.findtext("polarisation")=="VH"]
    replica,=[r for r in doc.findall(".//replicaInformation") if r.findtext("swath")=="IW1"]
    assert replica.findtext("referenceReplica/chirpSource")=="Nominal"
    fs=4*37.53472224e6*3/7
    dl=[r for r in doc.findall(".//downlinkInformation") if r.findtext("swath")=="IW1"]
    assert dl and all(abs(float(r.findtext("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation"))-fs)<1.e-4
                      and abs(float(r.findtext("downlinkValues/pri"))-p["pri"])<1.e-12 and int(r.findtext("downlinkValues/rank"))==p["rank"] for r in dl)
    suppression=float(ins.findtext(".//deltaTSuppr"))
    repeat=float(replica.findtext("referenceReplica/timeDelay"))
    bias=float(calibration.findtext("swstBias"))
    return dict(fs=fs,physical_range_origin_s=p["rank"]*p["pri"]+p["swst"]+suppression-repeat-bias,
                carrier_hz=float(doc.findtext(".//radarFrequency")),instrument_model=name,delta_suppression_s=suppression,
                polar_swst_bias_s=bias,reference_replica_time_delay_s=repeat)


def ground_check(xmls,orb):
    ranges=[];times=[];state=[]
    for file in xmls:
        doc=ET.parse(file)
        for r in doc.findall(".//orbitList/orbit"):
            t=(october.iso(r.findtext("time"))-EPOCH).total_seconds()
            if abs(t)<100:
                loc=np.array([float(r.findtext("position/"+k)) for k in "xyz"])
                state.append(float(np.linalg.norm(loc-orb(t))))
        for r in doc.findall(".//geolocationGridPoint"):
            t=(october.iso(r.findtext("azimuthTime"))-EPOCH).total_seconds()
            if not 0<=t<=34:
                continue
            lon,lat,height=[float(r.findtext(k)) for k in ("longitude","latitude","height")]
            lo,la=np.deg2rad([lon,lat]);e2=6.6943799901413165e-3
            n=6378137/np.sqrt(1-e2*np.sin(la)**2)
            point=np.array([(n+height)*np.cos(la)*np.cos(lo),(n+height)*np.cos(la)*np.sin(lo),(n*(1-e2)+height)*np.sin(la)])
            tau=float(r.findtext("slantRangeTime"));ranges.append(np.linalg.norm(orb(t)-point)-299792458*tau/2)
            tzero=brentq(lambda v:np.dot(orb(v)-point,orb(v,1)),t-1,t+1)
            times.append((tzero-t)*1000)
    def stats(x):
        return dict(n=len(x),median=float(np.median(x)),abs_p95=float(np.quantile(abs(np.array(x)),.95)),abs_max=float(np.max(abs(np.array(x)))))
    assert len(ranges)>50 and len(state)>5
    out=dict(slant_range_residual_m=stats(ranges),zero_doppler_residual_ms=stats(times),poe_vs_grd_states_m=stats(state))
    # The selected grid is 120 m. A 1 ms azimuth shift is under 8 m at orbital velocity.
    assert out["slant_range_residual_m"]["abs_p95"]<10 and out["zero_doppler_residual_ms"]["abs_p95"]<1.
    return out


def setup():
    with ThreadPoolExecutor(2) as ex:
        a=ex.submit(annotations);b=ex.submit(orbit)
        xmls=a.result();name,orb=b.result()
    checks=ground_check(xmls,orb)
    write(HERE/"geometry.json",dict(precise_orbit=name,grd_products=[p.parent.name for p in xmls],**checks))


if __name__=="__main__":
    setup()

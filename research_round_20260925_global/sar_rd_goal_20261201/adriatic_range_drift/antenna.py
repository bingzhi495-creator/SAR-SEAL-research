"""Read named instrument-calibration angular-response tables and the matching public catalogue."""
from hashlib import md5
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import json
import re
import numpy as np
import requests

HERE=Path(__file__).resolve().parent
PRODUCT="S1A_IW_SLC__1SDV_20221006T051946_20221006T052013_045317_056AF5_783D"
MEMBER="s1a-iw2-slc-vh-20221006t051946-20221006t052011-045317-056af5-002.xml"
OID="ed958aec-53db-5fcf-b1fe-2530ac2e0da0"
NODES=f"https://download.dataspace.copernicus.eu/odata/v1/Products({OID})/Nodes({PRODUCT}.SAFE)/Nodes(annotation)"
CAL="https://sar-mpc.eu/download/55282da1-679d-4ecf-aeef-d06b024451cf/"


def crossing(angle,db):
    peak=int(np.argmax(db));level=db[peak]-3
    left=int(np.flatnonzero(db[:peak]<level)[-1])
    right=peak+int(np.flatnonzero(db[peak:]<level)[0])
    def interpolate(i,j):
        return angle[i]+(angle[j]-angle[i])*(level-db[i])/(db[j]-db[i])
    l=interpolate(left,left+1);h=interpolate(right-1,right)
    return [float(l),float(h)],float(h-l)


def status(session,url):
    with session.get(url,allow_redirects=False,stream=True,headers={"Range":"bytes=0-255"},timeout=20) as r:
        return r.status_code


def main():
    shared=Path("D:/SAR_PUBLIC_RD_CONTINUATION_20261201/adriatic_static_geometry/private")
    expected="S1A_AUX_CAL_V20190228T092500_G20210104T141310"
    allfiles=sorted(shared.glob("S1A_IW_GRDH*/manifest.safe"))
    assert len(allfiles)==3 and all(set(re.findall(r"S1A_AUX_CAL_V\d{8}T\d{6}_G\d{8}T\d{6}",f.read_text(encoding="utf8")))=={expected} for f in allfiles)
    with requests.Session() as ses:
        ses.auth=lambda rq:rq
        q=ses.get(CAL,timeout=30);q.raise_for_status()
        assert len(q.content)==625768 and md5(q.content).hexdigest()=="a6d9649370820c4852602fa58147e846"
        with ZipFile(BytesIO(q.content)) as zip:
            name,=[n for n in zip.namelist() if n.startswith(expected+".SAFE/") and n.endswith("-aux-cal.xml")]
            root=ET.fromstring(zip.read(name))
        c,=[p for p in root.iter("calibrationParams") if p.findtext("swath")=="IW2" and p.findtext("polarisation")=="VH"]
        tables={}
        for tag in ("azimuthAntennaPattern","azimuthAntennaElementPattern"):
            a=c.find(tag);inc=float(a.findtext("azimuthAngleIncrement"))
            v=np.fromstring(a.findtext("values"),sep=" ")
            assert len(v)==int(a.find("values").attrib["count"]) and len(v)%2
            angle=(np.arange(len(v))-len(v)//2)*inc
            l,w=crossing(angle,v)
            tables[tag]=dict(samples=len(v),angle_increment_deg=inc,angle_support_deg=[float(angle[0]),float(angle[-1])],
                boresight_db=float(v[len(v)//2]),maximum_db=float(v.max()),
                measured_table_maximum_relative_angle_deg=float(angle[np.argmax(v)]),
                relative_3dB_crossings_deg=l,relative_3dB_width_deg=w)
        directory=ses.get(NODES+"/Nodes",timeout=30);directory.raise_for_status()
        member,=[m for m in directory.json()["result"] if m["Name"]==MEMBER]
        source=NODES+f"/Nodes({MEMBER})/$value"
        code=status(ses,source)
    result=dict(official_aux_cal=expected,archives_verified_by_three_same_pass_manifests=True,
        auxiliary_archive=CAL,auxiliary_source_bytes=625768,auxiliary_md5="a6d9649370820c4852602fa58147e846",
        swath="IW2",polarisation="VH",tables=tables,slc_directory=NODES+"/Nodes",annotation_source=source,
        exact_member_listed_size=member["ContentLength"],anonymous_content_HTTP_status=code,
        independent_unwrapped_absolute_doppler_Hz=None,
        source_specs="https://sentiwiki.copernicus.eu/__attachments/1673968/S1-RS-MDA-52-7443%20-%20Sentinel-1%20IPF%20Auxiliary%20Product%20Specification%202024%20-%203.14.3.pdf")
    (HERE/"antenna.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

"""Replay Borneo fixed control geometry with the actual production IW2/VH gain pattern."""

from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile

import numpy as np
import requests


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"borneo_3aed_fixed_range_controls"))
import controls
sys.path.insert(0, str(HERE.parent/"baltic_production_antenna_support"))
import study as mpc


GRD = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/8/13/IW/DV/"
SLICES = ("S1A_IW_GRDH_1SDV_20240813T220556_20240813T220625_055200_06BA72_42E3",
          "S1A_IW_GRDH_1SDV_20240813T220625_20240813T220650_055200_06BA72_AF74")
INS = "S1A_AUX_INS_V20190228T092500_G20211103T111906"


def source_manifests():
    checked = []
    for item in SLICES:
        url = GRD + item + "/manifest.safe"
        body, _ = mpc.download(url, 40000)
        metadata = {n.get("role"):n.get("name").rsplit("/",1)[-1].removesuffix(".SAFE")
                    for n in mpc.parse_xml(body).findall(".//resource")
                    if n.get("role") in ("AUX_CAL","AUX_INS","Level-0 Product")}
        if (metadata["AUX_CAL"] != mpc.CAL or metadata["AUX_INS"] != INS
                or "_055200_06BA72_" not in metadata["Level-0 Product"]):
            raise ValueError("Production source manifest differs from the public datatake")
        constraint = {"manifest": url, "body_bytes":len(body),"sha256":sha256(body).hexdigest()}
        checked.append(constraint | metadata)
    if not checked[0]["Level-0 Product"].endswith("_3AED") or not checked[1]["Level-0 Product"].endswith("_3AB3"):
        raise ValueError("Unexpected exact/adjacent RAW source lineage")
    return checked


def iw2_table():
    with requests.Session() as session:
        session.trust_env = False
        session.auth = lambda q:q
        with session.get(mpc.MPC_PUBLIC, allow_redirects=False, stream=True, timeout=(7, 15)) as response:
            if response.status_code not in (302, 303, 307):
                raise ValueError("Unexpected auxiliary response")
            location=urljoin(mpc.MPC_PUBLIC,response.headers.get("Location",""))
    parsed=urlsplit(location)
    path=f"/s1ece-archive/s1website/S1A/AUX_CAL/2019/02/28/{mpc.CAL}.SAFE.zip"
    if (parsed.scheme,parsed.hostname,parsed.path)!=("https","obs.eu-nl.otc.t-systems.com",path):
        raise ValueError("Unexpected public AUX_CAL archive route")
    block=f"0-{mpc.ARCHIVE_BYTES-1}"
    body,headers=mpc.download(location,mpc.ARCHIVE_BYTES,206,{"Range":f"bytes={block}","Accept-Encoding":"identity"})
    if len(body)!=mpc.ARCHIVE_BYTES or headers["Content-Range"]!=f"bytes {block}/{mpc.ARCHIVE_BYTES}" or md5(body).hexdigest()!=mpc.ARCHIVE_MD5:
        raise ValueError("Unexpected public AUX_CAL length or digest")
    with ZipFile(BytesIO(body)) as store:
        entry=store.getinfo(f"{mpc.CAL}.SAFE/data/s1a-aux-cal.xml")
        if entry.file_size>6_000_000:
            raise ValueError("Unexpected official archive member size")
        doc=mpc.parse_xml(store.read(entry))
    (row,)=[n for n in doc.findall(".//calibrationParams") if n.findtext("swath")=="IW2" and n.findtext("polarisation")=="VH"]
    table=row.find("azimuthAntennaPattern")
    values=np.fromstring(table.findtext("values"),sep=" ")
    increment=float(table.findtext("azimuthAngleIncrement"))
    if increment<=0 or len(values)!=int(table.find("values").get("count")) or len(values)%2!=1 or not np.isfinite(values).all():
        raise ValueError("Unsupported calibrated pattern geometry")
    angle=(np.arange(len(values))-len(values)//2)*increment
    windows={str(db):mpc.crossings(angle,values,db) for db in (3,6)}
    low,high=windows["3"]
    if not windows["6"][0]<=low<0<high<=windows["6"][1]:
        raise ValueError("Invalid gain crossings")
    return {"archive":mpc.CAL,"url":mpc.MPC_PUBLIC,"compressed_bytes":len(body),"md5":md5(body).hexdigest(),
            "sha256":sha256(body).hexdigest(),"samples":len(values),"increment_deg":increment,
            "gain_intervals_deg_on_table_grid":windows,
            "segment_selection":"first interpolation bracket nearest to peak on each side",
            "peak_offset_deg":float(angle[np.argmax(values)])}


def run():
    aux=iw2_table()
    inputs=source_manifests()
    lo,hi=aux["gain_intervals_deg_on_table_grid"]["3"]
    # Reuse the inspected centered-sweep code with the conservative sub-interval of its measured pattern.
    radius=min(-lo,hi)
    controls.NOMINAL_HALF_BEAM_DEG=radius
    replay=controls.run()
    return {"production_manifests":inputs,"iw2_vh_aux_cal":aux,"conservative_symmetric_inner_half_angle_deg":radius,
            "measured_pattern_projected_window_replay":replay["verified_geometry"],
            "total_application_body_bytes":aux["compressed_bytes"]+sum(x["body_bytes"] for x in inputs)
                                         +replay["source_application_body_bytes"],
            "flight_specific_boresight_calibrated":False,"additional_waveform_bytes":0,"formal_scores_present":False}


if __name__=="__main__":
    value=run()
    (HERE/"receipt.json").write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(value["iw2_vh_aux_cal"],[(q["group"],q["uncalibrated_centered_nominal_beam_sensitivity"]) for q in value["measured_pattern_projected_window_replay"]])

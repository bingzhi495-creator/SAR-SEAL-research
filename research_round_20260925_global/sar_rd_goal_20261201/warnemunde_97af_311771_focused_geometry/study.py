"""Audit exact Warnemünde 97AF/5A1C focused lineage and public civil water geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import sleep
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from requests import RequestException
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError as StreamError

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
G=runpy.run_path(str(PUBLIC/"horten_a8bd_092712_geometry"/"study.py"))
PACK=runpy.run_path(str(PUBLIC/"horten_194f_vv_vh_synchronous"/"pair.py"))
GEO=G["GEO"]
UTC=GEO["utc"]
C=G["C"]
F_REF=G["F_REF"]
BURST=311771
PARENT="S1D_IW_RAW__0SDV_20261206T165204_20261206T165236_005787_00B231_97AF.SAFE"
SLC="S1D_IW_SLC__1SDV_20261206T165206_20261206T165233_005787_00B231_5A1C"
ARCHIVE="https://nbstds.met.no/thredds/fileServer/nbsArchive/S1D/2026/12/06/IW/"+SLC+".zip"
ASF="https://cmr.earthdata.nasa.gov/search/concepts/"
WFS="https://www.geodaten-mv.de/dienste/atkis_bdlm_wfs_sf"
CMR={"VV":"G4442603137-ASF","VH":"G4442603202-ASF"}
SHORE=("AX_Hafenbecken","AX_Meer")
REGION=(12.045,54.135,12.125,54.203)
# Broad civilian harbor and near-shore reference only; all results are validity counts.
ANCHORS={"north_outer_harbor":(12.0930,54.1850),"south_channel":(12.0950,54.1650),
         "civil_port_reference":(12.0950,54.1750)}
TARGET=UTC("2026-12-06T16:52:20.960373Z")
EPOCH=TARGET.replace(minute=0,second=0,microsecond=0)
TO_GRID=Transformer.from_crs(4326,25833,always_xy=True)
ECEF=Transformer.from_crs(4979,4978,always_xy=True)


def seconds(time):
    return (time-EPOCH).total_seconds()


def get_bounded(url,cap,params=None):
    for i in range(3):
        try:
            return GEO["get_public"](url,cap,params)
        except (RequestException,StreamError):
            if i==2: raise
            sleep(i+.5)


def exact_focused():
    a=PACK["StrictArchive"](ARCHIVE,cap=1_200_000)
    with ZipFile(a) as z:
        entry,=[x for x in z.namelist() if x.endswith("/manifest.safe")]
        m=z.read(entry)
        options=(x for x in z.namelist() if Path(x).parent.name=="annotation")
        vh,=[x for x in options if "-iw1-slc-vh-" in x and x.endswith(".xml")]
        data=z.read(vh)
    doc=ET.fromstring(m)
    manifest=doc.findall(".//{*}resource")
    parents={Path(x.get("name")).name for x in manifest if x.get("role")=="Level-0 Product"}
    if parents!={PARENT}:
        raise ValueError("Exact NBS 5A1C manifest does not identify 97AF as the original science source")
    aux={a.get("role"):Path(a.get("name")).name for a in manifest
         if a.get("role") in ("AUX_INS","AUX_CAL","AUX_PP1","AUX_PRE")}
    orbits={int(x.text) for x in doc.findall(".//{*}relativeOrbitNumber")}
    if orbits!={146}:
        raise ValueError("Unexpected physical relative orbit")
    root=ET.fromstring(data)
    chart=GEO["selected"](root,BURST)
    if chart is None or chart["sensing_first"]!=TARGET or chart["absolute_id"]!=12428232:
        raise ValueError("5A1C truly read IW1 annotation differs from 311771 exact official burst")
    headers=root.find("./adsHeader")
    product=root.find("./generalAnnotation/productInformation")
    radar={"prf_from_production":1/float(root.findtext(".//downlinkValues/pri")),
           "pulse_interval_s":float(root.findtext(".//downlinkValues/pri")),
           "downlink_rank":int(root.findtext(".//downlinkValues/rank")),
           "carrier_hz":float(product.findtext("radarFrequency")),
           "azimuth_steering_deg_s":float(product.findtext("azimuthSteeringRate")),
           "focused_range_sampling_rate_hz":float(product.findtext("rangeSamplingRate")),
           "reference_replica_delay_s":float(root.findtext(".//referenceReplica/timeDelay")),
           "azimuth_time_interval_s":float(root.findtext(".//imageInformation/azimuthTimeInterval")),
           "focused_range_pixel_spacing_m":float(root.findtext(".//imageInformation/rangePixelSpacing"))}
    next_sensing=min([GEO["utc"](row.findtext("sensingTime")) for id_,_,row in GEO["burst_rows"](root) if id_>BURST])
    proof={"url":a.url,"manifest_sha256":sha256(m).hexdigest(),"verified_level0_science_parent":PARENT,
           "exact_product_relative_orbit":146,"matching_focused_abs_burst_id":chart["absolute_id"],
           "matching_relative_burst_id":chart["relative_id"],"matching_burst_index":chart["index"],
           "platform_from_product":headers.findtext("missionId"),"processing_auxiliaries":aux,
           "real_vh_annotation_bytes":len(data),"actual_archive_metadata_bytes":a.transferred,
           "real_vh_annotation_sha256":sha256(data).hexdigest(),"vh_annotation_name":Path(vh).name,
           "range_206_status_verified":True,"first_focused_zero_doppler_time":chart["first_zero_doppler"].isoformat(),
           "first_sensing_time":chart["sensing_first"].isoformat(),"next_annotated_burst_sensing_time":next_sensing.isoformat(),
           "valid_vh_lines":sum(x>=0 for x in chart["first_valid_sample"]),"radar":radar}
    return root,chart,proof


def production_from_exact_receipt(focused):
    b=PUBLIC/"horten_311802_beam_support_audit"/"results.json"
    src=PUBLIC/"horten_311802_range_clock_audit"/"results.json"
    beam=json.loads(b.read_bytes())["production_beam"]
    prior=json.loads(src.read_bytes())
    expected={k:v["name"]+".SAFE" for k,v in beam["auxiliary"].items()}
    if any(focused["processing_auxiliaries"][k]!=v for k,v in expected.items()):
        raise ValueError("Same-product instrument and beam proof is unavailable")
    source=prior["calculation"]["matched_iw1"]
    if abs(source["pri_s"]-focused["radar"]["pulse_interval_s"])>1e-12:
        raise ValueError("Nominal PRI differs from previously verified same-take IW1 measurement")
    bias=source["swst_bias_s"] if "swst_bias_s" in source else -6.4576909e-9
    # Previous same-take IW1 nominal range origin is provisional here until actual 97AF packet range settings.
    provisional={"pri_s":source["pri_s"],"swst_s_from_previous_burst":source["swst_s"],
                 "assumed_native_decimation":8,"assumed_native_sample_rate_hz":F_REF*12/7,
                 "assumed_range_spacing_m":C/(2*F_REF*12/7),"origin_model_not_locked_to_this_raw":True}
    rank=focused["radar"]["downlink_rank"]
    header=rank*provisional["pri_s"]+provisional["swst_s_from_previous_burst"]
    pdu=header+G["SUPPRESSION"]
    ipf=pdu-focused["radar"]["reference_replica_delay_s"]-bias
    provisional["range_origins_m"]={"pdu_suppression":pdu*C/2,"production_sensitivity":ipf*C/2}
    return {"matching_manifest_aux":expected,"source_verified_beam_sha256":sha256(b.read_bytes()).hexdigest(),
            "lobe_bounds_deg":beam["ranges"],"expected_sweep_echoes":beam["emitted_count"],
            "steering_rate_deg_s":beam["rate"],"prior_97af_native_range_not_measured":provisional}


def polarization(pol):
    b,receipt=get_bounded(ASF+CMR[pol]+".umm_json",20000)
    u=json.loads(b)
    attrs={x["Name"]:x["Values"][0] for x in u["AdditionalAttributes"]}
    if (attrs["BURST_ID_FULL"],attrs["POLARIZATION"],attrs["ASCENDING_DESCENDING"])!=("146_311771_IW1",pol,"ASCENDING"):
        raise ValueError("Official metadata resolves to a different burst/polarisation")
    bounds=u["TemporalExtent"]["RangeDateTime"]
    if UTC(bounds["BeginningDateTime"])!=TARGET or not u["GranuleUR"].endswith("_5A1C-BURST"):
        raise ValueError("Official polarisation is not this exact package and sensing clock")
    source=u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    p=[Polygon([(x["Longitude"],x["Latitude"]) for x in a["Boundary"]["Points"]]) for a in source]
    return unary_union(p),{"concept_id":CMR[pol],"granule":u["GranuleUR"],"range_utc":bounds,"http_read":receipt}


def valid_pixel(root,chart,point):
    vectors=GEO["orbit_vectors"](root)
    orbit=CubicHermiteSpline([seconds(v[0]) for v in vectors],[v[2] for v in vectors],
                             [v[3] for v in vectors],axis=0,extrapolate=False)
    xyz=np.asarray(ECEF.transform(*point,0.))
    azref=seconds(chart["first_zero_doppler"])
    info=root.find("./imageAnnotation/imageInformation")
    dt=float(info.findtext("azimuthTimeInterval"))
    dr=float(info.findtext("rangePixelSpacing"))
    rg0=float(info.findtext("slantRangeTime"))*C/2
    bounds=(azref-.5,azref+(chart["height"]-1)*dt+.5)
    fd=lambda z:float((orbit(z)-xyz) @ orbit(z,1))
    if fd(bounds[0])*fd(bounds[1])>0:
        return False
    d=brentq(fd,*bounds)
    pixel=int(round((d-azref)/dt))
    column=(np.linalg.norm(orbit(d)-xyz)-rg0)/dr
    return bool(0<=pixel<chart["height"] and 0<=chart["first_valid_sample"][pixel]<=column<=chart["last_valid_sample"][pixel])


def ring(r):
    text=r.findtext(".//{*}posList")
    if text is None:
        text=" ".join(x.text for x in r.findall(".//{*}pos"))
    values=list(map(float,text.split()))
    if len(values)<8 or len(values)%2:
        raise ValueError("Unexpected additive ATKIS water boundary dimensions")
    return list(zip(values[::2],values[1::2]))


def water_layer(layer,region):
    a,b=region.bounds[:2],region.bounds[2:]
    bbox=",".join(str(round(v)) for v in (*a,*b))+",urn:ogc:def:crs:EPSG::25833"
    query={"service":"WFS","version":"2.0.0","request":"GetFeature",
           "typeNames":"adv:"+layer,"bbox":bbox,"count":60}
    b,read=get_bounded(WFS,450000,query)
    doc=ET.fromstring(b)
    returned=int(doc.get("numberReturned","-1"))
    if not 0<returned<60 or returned!=int(doc.get("numberMatched","-1")):
        raise ValueError("Bounded civil water response is empty, truncated or exception")
    polygons=[]
    for item in doc.findall(".//{*}Polygon"):
        coords=ring(item.find("./{*}exterior"))
        if any(not (200000<x<600000 and 5e6<y<7e6) for x,y in coords):
            raise ValueError("Official water geometry EPSG/axis does not match projected request")
        p=Polygon(coords,[ring(h) for h in item.findall("./{*}interior")])
        polygons.append(p if p.is_valid else p.buffer(0))
    if not polygons:
        raise ValueError("ATKIS water layer did not return area polygons")
    return unary_union(polygons),{"type":layer,"HTTP":read,"features":returned,"polygon_count":len(polygons)}


def run():
    with ThreadPoolExecutor(5) as pool:
        exact=pool.submit(exact_focused)
        assets={label:pool.submit(polarization,label) for label in CMR}
        area=transform(TO_GRID.transform,box(*REGION))
        water={label:pool.submit(water_layer,label,area) for label in SHORE}
        root,chart,product=exact.result()
        proof={pol:f.result() for pol,f in assets.items()}
        layer={label:f.result() for label,f in water.items()}
    beam=production_from_exact_receipt(product)
    common=proof["VH"][0].intersection(proof["VV"][0])
    mask=area.intersection(transform(TO_GRID.transform,common))
    mapped=unary_union([x[0] for x in layer.values()]).intersection(mask)
    a={label:{"in_nominal_both_polarizations":common.covers(Point(pt)),
              "in_actual_focused_vh_valid_line_sample_model":valid_pixel(root,chart,pt),
              "in_official_harbor_or_sea_water_layer":mapped.covers(Point(*TO_GRID.transform(*pt)))}
       for label,pt in ANCHORS.items()}
    return {"exact_focused_and_parent":product,"existing_same_take_beam_parameters":beam,
            "official_polarization_bursts":{p:v[1] for p,v in proof.items()},
            "area_sources":{p:v[1] for p,v in layer.items()},
            "official_classes_port_and_sea_area_km2":mapped.area/1e6,
            "civil_box_common_nominal_footprint_km2":mask.area/1e6,"aggregate_public_port_anchor_checks":a,
            "new_raw_waveform_science_bytes":0,"new_focused_science_pixel_bytes":0,"AIS_records_read":0,
            "formally_independently_scoreable_water_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    opt=cli.parse_args()
    d=run()
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(d["aggregate_public_port_anchor_checks"],sort_keys=True),flush=True)


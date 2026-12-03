"""Public Sentinel-1 geometry and predetermined land calibration centers."""
from datetime import datetime, timezone
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import requests
from scipy.interpolate import CubicHermiteSpline
import shapely
from shapely.geometry import shape
from shapely.ops import transform, unary_union

EPOCH=datetime(2024,10,26,5,8,38,tzinfo=timezone.utc)
ORBIT="https://s1-orbits.s3.us-west-2.amazonaws.com/AUX_POEORB/S1A_OPER_AUX_POEORB_OPOD_20241115T070633_V20241025T225942_20241027T005942.EOF"
ANNOTATION="https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D/annotation/iw-vv.xml"
MANIFEST=ANNOTATION.rsplit("/annotation/",1)[0]+"/manifest.safe"
AUX="S1A_AUX_INS_V20190228T092500_G20211103T111906"
CATALOG="https://api.daac.asf.alaska.edu/services/search/param"
LAND_STEP=480.
BLOCK=3840.


def get(url,cap,params=None):
    with requests.get(url,params=params,auth=lambda r:r,stream=True,timeout=(10,25)) as r:
        r.raise_for_status()
        blob=r.raw.read(cap+1,decode_content=True)
    if len(blob)>cap:
        raise ValueError("Public geometry byte budget exceeded")
    return blob


def public_geometry(project,group=10):

    search=dict(dataset="SLC-BURST",processingLevel="BURST",platform="Sentinel-1A",absoluteOrbit=56269,
                start="2024-10-26T05:08:35Z",end="2024-10-26T05:09:13Z",output="geojson",maxResults=150)
    raw=get(CATALOG,384<<10,search)
    audit=json.loads((project/"october_focus_reference/burst_audit.json").read_bytes())
    key,=[g for g in audit["groups"] if g["index"]==group]
    assert key["swath"]=="IW3" and key["end_basis"]=="last_measured_packet"
    rows=[]
    for item in json.loads(raw)["features"]:
        meta=item["properties"]
        if (meta["polarization"]=="VV" and meta["burst"]["subswath"]=="IW3" and
            meta["burst"]["relativeBurstID"]==key["relative_burst_id"] and
            key["slc_parent"].removesuffix(".SAFE") in meta["url"]):
            rows.append(item)
    one,=rows
    return land_anchors(one,project,len(raw))


def land_anchors(one,project,metadata_bytes):
    import shapefile
    from pyproj import Transformer
    region=shape(one["geometry"])
    p=Transformer.from_crs(4326,3035,always_xy=True)
    projected=transform(p.transform,region)
    core=projected.buffer(-240.)
    land_file=project/"geometry_local/ne_10m_land.zip"
    sources=shapefile.Reader(str(land_file))
    a,b,c,d=region.bounds
    land=[]
    for rec in sources.iterShapes():
        x,y,z,w=rec.bbox
        if x <= c and z >= a and y <= d and w >= b:
            land.append(shape(rec.__geo_interface__).intersection(region.buffer(.01)))
    land=transform(p.transform,unary_union(land)).buffer(-240.).intersection(core)
    if land.is_empty:
        cells=np.empty((0,2))
    else:
        xlo,ylo,xhi,yhi=land.bounds
        xs=np.arange(np.ceil(xlo/LAND_STEP),np.floor(xhi/LAND_STEP)+1)
        ys=np.arange(np.ceil(ylo/LAND_STEP),np.floor(yhi/LAND_STEP)+1)
        cells=np.stack(np.meshgrid(xs,ys),axis=-1).reshape(-1,2)*LAND_STEP
        cells=cells[shapely.covers(land,shapely.points(cells))]
    assert len(cells)<12000 and core.area>0
    tiles=np.floor(cells/BLOCK).astype(int)
    fold=(tiles[:,0]+2*tiles[:,1]) % 4
    unproject=Transformer.from_crs(3035,4326,always_xy=True)
    geo=Transformer.from_crs(4979,4978,always_xy=True)
    lon,lat=unproject.transform(*cells.T)
    xyz=np.asarray(geo.transform(lon,lat,np.zeros(len(lon)))).T
    details=dict(product_id=one["properties"]["fileID"],source=CATALOG,metadata_bytes=metadata_bytes,
                 projected_nominal_km2=projected.area/1e6, land_inner_km2=land.area/1e6,
                 grid_step_m=LAND_STEP, coastline_guard_m=240,
                 land_grid_count=len(xyz),counts_by_fold=np.bincount(fold,minlength=4).tolist(),
                 grid_sha256=sha256(cells.astype("<f8").tobytes()).hexdigest(),
                 geographic_blocks=len(np.unique(tiles,axis=0)))
    return xyz,fold,details


def read_calibration():
    xml=get(ANNOTATION,4<<20)
    doc=ET.fromstring(xml)
    assert doc.findtext(".//adsHeader/polarisation")=="VV"
    manifest=get(MANIFEST,1<<20)
    assert AUX.encode() in manifest
    repl,=[r for r in doc.findall(".//replicaInformation") if r.findtext("swath")=="IW3"]
    assert repl.findtext("referenceReplica/chirpSource")=="Nominal"
    response=get("https://sar-mpc.eu/api/v1/",256<<10,dict(product_name=AUX,format="json"))
    indexed,=[q for q in json.loads(response)["results"] if q["product_name"]==AUX]
    archive=get(indexed["remote_url"],8<<20)
    assert len(archive)==indexed["size"] and "md5:"+md5(archive).hexdigest()==indexed["hash"]
    with ZipFile(BytesIO(archive)) as z:
        name,=[x for x in z.namelist() if "/data/" in x and x.endswith(".xml")]
        aux=ET.fromstring(z.read(name))
    row,=[r for r in aux.iter("internalCalibrationParams") if r.findtext("swath")=="IW3" and r.findtext("polarisation")=="VV"]
    bias=float(aux.findtext(".//deltaTSuppr"))-float(repl.findtext("referenceReplica/timeDelay"))-float(row.findtext("swstBias"))
    cal=dict(annotated_antenna_steering_deg_per_s=doc.findtext(".//azimuthSteeringRate"),
             annotation_sha256=sha256(xml).hexdigest(), annotation_bytes=len(xml),
             manifest_bytes=len(manifest), instrument_archive_bytes=len(archive),
             instrument_archive_md5=md5(archive).hexdigest(), instrument_aux=AUX,
             public_annotation=ANNOTATION, public_manifest=MANIFEST,
             public_instrument_url=indexed["remote_url"],
             offset_timer_seconds=bias,carrier_hz=float(doc.findtext(".//radarFrequency")))
    return cal


def read_orbit():
    raw=get(ORBIT,6<<20)
    rows=ET.fromstring(raw).findall(".//OSV")
    times=np.array([(datetime.fromisoformat(r.findtext("UTC").removeprefix("UTC=")).replace(tzinfo=timezone.utc)
                     -EPOCH).total_seconds() for r in rows])
    mask=np.abs(times)<160.
    actual=[r for r,keep in zip(rows,mask,strict=True) if keep]
    assert len(actual)>=30 and times[mask][0]<-120 and times[mask][-1]>120
    state=lambda names: np.array([[float(r.findtext(i)) for i in names] for r in actual])
    orbit=CubicHermiteSpline(times[mask],state(("X","Y","Z")),state(("VX","VY","VZ")),extrapolate=False)
    return orbit,dict(source_url=ORBIT,source_bytes=len(raw),source_sha256=sha256(raw).hexdigest(),
                      local_OSVs=len(actual))


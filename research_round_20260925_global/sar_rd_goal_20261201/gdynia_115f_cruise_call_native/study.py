"""Measure a preselected wet cruise-berth vicinity using bounded public IW Level-0."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError


HERE = Path(__file__).resolve().parent
BASE_FILE = HERE.parent/"wales_82c1_wavenet_native_control"/"measure.py"
BASE = runpy.run_path(str(BASE_FILE))
REF = BASE["reference"]
REF.BASE = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
            "s1a-iw-raw-s-vv-20230615t162813-20230615t162846-048999-05e471.zarr/")
REF.RAW = "S1A_IW_RAW__0SDV_20230615T162813_20230615T162846_048999_05E471_115F.SAFE"
GRD_HOME = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2023/6/15/IW/DV/"
REF.GRD = GRD_HOME+"S1A_IW_GRDH_1SDV_20230615T162817_20230615T162842_048999_05E471_1480/"
ADJACENT = GRD_HOME+"S1A_IW_GRDH_1SDV_20230615T162842_20230615T162907_048999_05E471_67B8/"
REF.EPOCH = datetime(2023, 6, 15, 16, 28, tzinfo=timezone.utc)
REF.GPS_AT_EPOCH = (REF.EPOCH-datetime(1980,1,6,tzinfo=timezone.utc)).total_seconds()+18
REF.ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20230705T080713_V20230614T225942_20230616T005942.EOF"
REF.ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2023/06/"+REF.ORBIT_FILE+".zip"
REF.AUX = {
    "AUX_INS": ("S1A_AUX_INS_V20190228T092500_G20211103T111906", "2828035c-792f-4ded-be74-a4caecb63169", 222773,
                "d778165287291801e242ab0f04abd923"),
    "AUX_CAL": ("S1A_AUX_CAL_V20190228T092500_G20210104T141310", "55282da1-679d-4ecf-aeef-d06b024451cf", 625768,
                "a6d9649370820c4852602fa58147e846"),
}


def resilient_read(url, cap, **options):
    for attempt in range(3):
        try:
            return read_once(url,cap,**options)
        except (HTTPError,RuntimeError):
            if attempt == 2:
                raise


read_once=REF.read
REF.read=resilient_read


def footprint(ident, swath):
    raw, proof = REF.read(REF.CMR,36_000,params={"concept_id":ident,"page_size":1})
    item, = json.loads(raw)["feed"]["entry"]
    exact_raw = item["title"]==REF.RAW.removesuffix(".SAFE")+"-RAW"
    exact_burst = f"_{swath}_" in item["title"] and "_VV_" in item["title"]
    if (item["id"]!=ident or item["orbit_calculated_spatial_domains"]!=[{"orbit_number":"48999"}]
            or not (exact_raw if swath=="IW" else exact_burst)
            or not any("_048999_05E471_" in link["href"] for link in item["links"])):
        raise ValueError("Official object does not match the preselected datatake or swath")
    poly = unary_union([Polygon(np.fromstring(ring,sep=" ").reshape(-1,2)[:,::-1])
                        for group in item["polygons"] for ring in group])
    selected = {k:item[k] for k in ("id","title","time_start","time_end","polygons","orbit_calculated_spatial_domains")}
    proof["scientific_fields_sha256"] = sha256(json.dumps(selected,separators=(",", ":"),sort_keys=True).encode()).hexdigest()
    return item, poly, proof


def calibration():
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(REF.read, prefix+suffix, cap) for prefix,suffix,cap in (
            (REF.GRD,"manifest.safe",30_000),(REF.GRD,"annotation/iw-vv.xml",2_000_000),
            (ADJACENT,"manifest.safe",30_000))]
        jobs += [pool.submit(REF.orbit),*(pool.submit(REF.open_aux,key) for key in REF.AUX.items())]
        (manifest,mp),(note,npf),(late_m,lmp),(orbit,op),(_,ins,ip),(_,cal,cp) = [j.result() for j in jobs]
    def lineage(raw):
        return {tag.get("role"):tag.get("name").rsplit("/",1)[-1] for tag in REF.xml_bytes(raw).iter("resource")}
    primary, adjacent = lineage(manifest),lineage(late_m)
    if primary["Level-0 Product"]!=REF.RAW or adjacent["Level-0 Product"]==REF.RAW:
        raise ValueError("The source and adjacent official Level-0 lineage are inconsistent")
    if any(q[key]!=v[0]+".SAFE" for key,v in REF.AUX.items() for q in (primary,adjacent)):
        raise ValueError("Unexpected production auxiliary declaration")
    annotated = REF.xml_bytes(note)
    fields=("missionId","absoluteOrbitNumber","missionDataTakeId","polarisation")
    if tuple(annotated.find("adsHeader").findtext(k) for k in fields)!=("S1A","48999","386161","VV"):
        raise ValueError("Unexpected acquisition or polarization")
    def replica(xml):
        obj, = [v.find("referenceReplica") for v in xml.iter("replicaInformation") if v.findtext("swath")=="IW1"]
        if (obj.findtext("chirpSource"),obj.findtext("pgSource")) != ("Nominal","Extracted"):
            raise ValueError("Different chirp provenance")
        return float(obj.findtext("timeDelay"))
    repl=replica(annotated)
    block, = (s for s in ins.iter("internalCalibrationParams") if s.findtext("swath")=="IW1" and s.findtext("polarisation")=="VV")
    beam, = (s.find("azimuthAntennaPattern") for s in cal.iter("calibrationParams")
             if s.findtext("swath")=="IW1" and s.findtext("polarisation")=="VV")
    gains=np.fromstring(beam.findtext("values"),sep=" ")
    step=float(beam.findtext("azimuthAngleIncrement"))
    delay=float(ins.findtext(".//deltaTSuppr"))-repl-float(block.findtext("swstBias"))
    return dict(orbit=orbit,carrier=float(annotated.findtext(".//radarFrequency")),
                sweep=float(annotated.findtext(".//azimuthSteeringRate")),delays={"IW1":delay},
                angles={"IW1":(step*(np.arange(len(gains))-len(gains)//2),gains)},receipts=[mp,npf,lmp,op,ip,cp],
                replica_seconds=repl, adjacent_source_raw=adjacent["Level-0 Product"],
                official_instrument_tx_latch_s=float(ins.findtext(".//deltaTXLatch")))


def coordinates(lock):
    to_grid=Transformer.from_crs(4326,32634,always_xy=True).transform
    to_lonlat=Transformer.from_crs(32634,4326,always_xy=True).transform
    source=lock["sources"]
    def get(name):
        no=source[name]
        wire,proof=REF.read(f"https://api.openstreetmap.org/api/0.6/way/{no}/full",65_000)
        xml=ET.fromstring(wire)
        way,=[q for q in xml.findall("way") if q.get("id")==str(no)]
        nodes={n.get("id"):(float(n.get("lon")),float(n.get("lat"))) for n in xml.findall("node")}
        return [nodes[n.get("ref")] for n in way.findall("nd")],proof
    with ThreadPoolExecutor(max_workers=3) as pool:
        aux = pool.submit(BASE["read_public_grid"])
        wet = pool.submit(get,"outer_harbor_way")
        coast = pool.submit(get,"quay_way")
        (w,wp),(q,qp),(geoid,gp)=wet.result(),coast.result(),aux.result()
    if sha256(geoid).hexdigest()!=BASE["GEOID_SHA"]:
        raise ValueError("Wrong EGM96 height reference")
    sea=transform(to_grid,Polygon(w))
    quay=transform(to_grid,LineString(q))
    world=Point(*to_grid(*lock["registry_coordinate_wgs84"]))
    along=quay.interpolate(quay.project(world))
    along_v=np.array(along.coords[0]); delta=np.array(quay.coords[-1])-np.array(quay.coords[0]); delta/=np.linalg.norm(delta)
    normal=np.array([-delta[1],delta[0]])
    length=lock["controls"]["offshore_quay_normal_offset_m"]
    in_water=[v for v in (normal,-normal) if sea.contains(Point(*(along_v+length*v)))]
    if len(in_water)!=1:
        raise ValueError("Fixed registered shoreline normal is not uniquely selected by water agreement")
    away,=in_water
    physical=along_v+length*away
    points=np.array([physical,*[physical+t*delta+n*away for t,n in lock["controls"]["water_control_projected_offset_metres"]]])
    if not all(sea.contains(Point(*p)) for p in points):
        raise ValueError("Some predeclared cruise-berth controls are outside the named harbor")
    lonlat=np.column_stack(to_lonlat(*points.T))
    with TemporaryDirectory(prefix="115f_egm96_") as temp:
        p=Path(temp,"grid.tif");p.write_bytes(geoid)
        grid=Transformer.from_pipeline(f"+proj=vgridshift +grids={p.as_posix()} +multiplier=1")
        _,_,height=grid.transform(*lonlat.T,np.zeros(len(points)),errcheck=True)
        del grid
    earth=np.column_stack(BASE["TO_ECEF"].transform(*lonlat.T,height,errcheck=True))
    distance=[sea.boundary.distance(Point(*p)) for p in points]
    return lonlat, earth, dict(registry_offset_to_quay_m=world.distance(along), wet_sample_distances_to_boundary_m=distance,
                               wet_site_coordinate_wgs84=lonlat[0].tolist(), nominal_height_m=float(height[0])),[wp,qp,gp]


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--geometry",type=Path,required=True)
    arg.add_argument("--signal",type=Path)
    args=arg.parse_args()
    lock_bytes=(HERE/"prelock.json").read_bytes(); lock=json.loads(lock_bytes)
    read_radio=BASE["radio_metadata"]
    read_radio.__globals__["footprint"]=footprint
    packet_limits=lock | {"limits":lock["limits"] | {"header_prefix_each_bytes":3_000_000}}
    with ThreadPoolExecutor(max_workers=4) as pool:
        first=pool.submit(calibration); second=pool.submit(coordinates,lock); third=pool.submit(read_radio,lock,packet_limits)
        fourth=pool.submit(footprint,lock["raw_concept"],"IW")
        cal=first.result();coords,earth,cart,cart_proofs=second.result();radio=third.result()
        _, parent, raw_proof=fourth.result()
    if not all(parent.covers(Point(*point)) and radio["ear"].covers(Point(*point)) for point in coords):
        raise ValueError("Wet points must be within the official parent and burst")
    scope,plan=BASE["gate"](lock,lock,radio,cal,earth,lock["controls"])
    sources=cal["receipts"]+cart_proofs+radio["receipts"]+[raw_proof]
    transferred=sum(x["bytes"] for x in sources)
    if transferred>lock["limits"]["max_total_metadata_bytes"]:
        raise ValueError(f"Preselected metadata budget exceeded ({transferred} B)")
    opened,closed=(datetime.fromisoformat(v).replace(tzinfo=ZoneInfo(lock["scheduled_timezone"])) for v in lock["scheduled_quay_local"])
    center=REF.EPOCH+timedelta(seconds=float(np.mean(plan["times"])))
    if not opened<center<closed:
        raise ValueError("Measured pulse window falls outside the scheduled port call")
    summary=dict(prelock_sha256=sha256(lock_bytes).hexdigest(),inherited_measure_sha256=sha256(BASE_FILE.read_bytes()).hexdigest(),
                 geometry={"quay":scope | cart},metadata_receipts=sources,actual_metadata_bytes=transferred,
                 production=dict(replica_seconds=cal["replica_seconds"],adjacent_source_raw=cal["adjacent_source_raw"],
                                 official_instrument_tx_latch_s=cal["official_instrument_tx_latch_s"]),
                 civil_vessel_visit=dict(actual_historic_port_call_attested=1, vessel_time_at_radar=0,
                                         citations=lock["sources"], source_check_method="browser-rendered public documents",
                                         scheduled_utc=[v.astimezone(timezone.utc).isoformat() for v in (opened,closed)],
                                         center_since_scheduled_arrival_seconds=(center-opened).total_seconds(),
                                         scheduled_departure_since_center_seconds=(closed-center).total_seconds()),
                 scored_ship_count=0,whole_water_truth_km2=0)
    BASE["dump"](args.geometry,summary)
    if args.signal:
        cap = min(700_000,lock["limits"]["max_total_wire_echo_bytes"]//len(plan["jobs"]))
        result=BASE["signal"](lock,lock,plan,scope,radio,cal["carrier"],cap)
        total=sum(x["bytes"] for x in result["echo_proofs"])
        if not 0<total<=lock["limits"]["max_total_wire_echo_bytes"]:
            raise ValueError("Unexpected echo transfer total")
        BASE["dump"](args.signal,summary | dict(science={"quay":result},actual_echo_bytes=total))


if __name__=="__main__":
    main()

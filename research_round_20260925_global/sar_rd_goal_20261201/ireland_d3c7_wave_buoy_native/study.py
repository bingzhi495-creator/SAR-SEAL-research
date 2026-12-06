"""Measure native VH at two independently active western Ireland wave stations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform, unary_union
from urllib3.exceptions import HTTPError


HERE = Path(__file__).resolve().parent
INHERITED = HERE.parent / "wales_82c1_wavenet_native_control" / "measure.py"
BASE = runpy.run_path(str(INHERITED))
REF = BASE["reference"]
REF.BASE = ("https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
            "s1a-iw-raw-s-vh-20240713t182326-20240713t182358-054746-06aa71.zarr/")
REF.RAW = "S1A_IW_RAW__0SDV_20240713T182326_20240713T182358_054746_06AA71_D3C7.SAFE"
REF.GRD = ("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/7/13/IW/DV/"
           "S1A_IW_GRDH_1SDV_20240713T182329_20240713T182354_054746_06AA71_4C65/")
REF.EPOCH = datetime(2024, 7, 13, 18, 23, tzinfo=timezone.utc)
REF.GPS_AT_EPOCH = (REF.EPOCH-datetime(1980, 1, 6, tzinfo=timezone.utc)).total_seconds()+18
REF.ORBIT_FILE = "S1A_OPER_AUX_POEORB_OPOD_20240802T070815_V20240712T225942_20240714T005942.EOF"
REF.ORBIT = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/S1A/2024/07/"+REF.ORBIT_FILE+".zip"
AUX = {
    "AUX_INS": ("S1A_AUX_INS_V20190228T092500_G20211103T111906", "2828035c-792f-4ded-be74-a4caecb63169", 222773,
                "d778165287291801e242ab0f04abd923"),
    "AUX_CAL": ("S1A_AUX_CAL_V20190228T092500_G20240327T102320", "aba4c7b4-72bc-4680-b82e-6735182c2527", 626089,
                "e52f432c4d801879aad0a68cf29fdfb1"),
}
PUBLIC_STATIONS = "https://erddap.marine.ie/erddap/tabledap/IWaveBNetwork.csv"
C = BASE["C"]


def footprint(ident, swath):
    body, receipt = REF.read(REF.CMR, 36_000, params={"concept_id":ident,"page_size":1})
    item, = json.loads(body)["feed"]["entry"]
    exact_product = item["title"] == REF.RAW.removesuffix(".SAFE")+"-RAW"
    exact_burst = f"_{swath}_" in item["title"] and "_VH_" in item["title"]
    if (item["id"] != ident or item["orbit_calculated_spatial_domains"] != [{"orbit_number":"54746"}]
            or not (exact_product if ident == "G3157867652-ASF" else exact_burst)
            or not any("_054746_06AA71_" in link["href"] for link in item["links"])):
        raise ValueError("ASF item differs in the exact civil acquisition, swath or polarization")
    polygon = unary_union([Polygon(np.fromstring(ring,sep=" ").reshape(-1,2)[:,::-1])
                           for group in item["polygons"] for ring in group])
    if not polygon.is_valid or polygon.is_empty:
        raise ValueError("Invalid ASF geometry")
    documented = {key:item[key] for key in ("id", "title", "time_start", "time_end", "polygons", "orbit_calculated_spatial_domains")}
    sem = sha256(json.dumps(documented,separators=(",", ":"),sort_keys=True).encode()).hexdigest()
    return item, polygon, receipt | dict(scientific_fields_sha256=sem)


def production():
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(REF.read, REF.GRD+"manifest.safe", 30_000),
                pool.submit(REF.read, REF.GRD+"annotation/iw-vh.xml", 1_900_000), pool.submit(REF.orbit),
                *(pool.submit(REF.open_aux,arg) for arg in AUX.items())]
        (manifest, mr),(annotation, ar),(orbit, ore),(_,ins,ir),(_,cal,cr) = [x.result() for x in jobs]
    lineage = {x.get("role"): x.get("name").rsplit("/",1)[-1] for x in REF.xml_bytes(manifest).findall(".//resource")}
    if lineage.get("Level-0 Product") != REF.RAW or any(lineage.get(k)!=v[0]+".SAFE" for k,v in AUX.items()):
        raise ValueError("Focused public object is not the exact production descendant")
    annotated = REF.xml_bytes(annotation)
    chk = tuple(annotated.find("adsHeader").findtext(key) for key in (
        "missionId", "absoluteOrbitNumber", "missionDataTakeId", "polarisation"))
    if chk!=("S1A","54746","436849","VH"):
        raise ValueError("The GRD annotation belongs to a different lineage")
    replica, = (x.find("referenceReplica") for x in annotated.findall(".//replicaInformation") if x.findtext("swath")=="IW1")
    if (replica.findtext("chirpSource"),replica.findtext("pgSource")) != ("Nominal","Extracted"):
        raise ValueError("Unexpected production replica source")
    timing, = (x for x in ins.iter("internalCalibrationParams") if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VH")
    swath, = (x for x in ins.iter("swathParams") if x.findtext("swath")=="IW1")
    beam, = (x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
             if x.findtext("swath")=="IW1" and x.findtext("polarisation")=="VH")
    values = np.fromstring(beam.findtext("values"),sep=" ")
    steps = float(beam.findtext("azimuthAngleIncrement"))
    if not np.isfinite(values).all() or steps <= 0 or len(values)!=int(beam.find("values").get("count")):
        raise ValueError("Missing production VH antenna pattern")
    correction = float(ins.findtext(".//deltaTSuppr"))-float(replica.findtext("timeDelay"))-float(timing.findtext("swstBias"))
    return dict(orbit=orbit, carrier=float(annotated.findtext(".//radarFrequency")),
                sweep=float(swath.findtext("radarParams/azimuthSteeringRate")), delays={"IW1":correction},
                angles={"IW1":(steps*(np.arange(len(values))-len(values)//2),values)},
                receipts=[mr, ar, ore, ir, cr], absolute_axis_independent=False,
                documented_tx_latch_s=float(ins.findtext(".//deltaTXLatch")))


def station_reports(lock):
    lo,hi = lock["independent_source"]["query_utc"]
    fields = "station_id,time,longitude,latitude,SignificantWaveHeight,SignificantWaveHeight_qc,instrument"
    query = f"{fields}&time%3E={lo}&time%3C={hi}"
    body, proof = REF.read(PUBLIC_STATIONS+"?"+query, 21_000)
    rows = list(csv.DictReader(io.StringIO(body.decode())))[1:]
    useful = {}
    for name, site in lock["sites"].items():
        reports = [(REF.sec(x["time"]),float(x["SignificantWaveHeight"]),float(x["SignificantWaveHeight_qc"]))
                   for x in rows if x["station_id"]==site["station"] and math.isfinite(float(x["SignificantWaveHeight"]))
                   and x["instrument"]=="Datawell WaveRider MkIII"
                   and [float(x["longitude"]),float(x["latitude"])]==site["site_wgs84"]]
        if len(reports)<3 or len(reports)!=len({x[0] for x in reports}):
            raise ValueError("The official archive lacks the required bracketing station measurements")
        useful[name] = sorted(reports)
    return useful, proof | dict(observations_all_stations=len(rows))


def water_and_heights(points, limit):
    with ThreadPoolExecutor(max_workers=2) as pool:
        datum = pool.submit(BASE["read_public_grid"])
        for attempt in range(3):
            try:
                water, wp = REF.read(REF.OCEAN_GIT,10_200_000)
                break
            except (HTTPError, RuntimeError):
                if attempt == 2:
                    raise
        geo, gp = datum.result()
    if sha256(water).hexdigest()!=REF.OCEAN_SHA or sha256(geo).hexdigest()!=BASE["GEOID_SHA"]:
        raise ValueError("Public sea mask or geoid does not match the fixed digest")
    clip = box(-10.35, 53.25, -9.85, 54.30)
    sea = unary_union([obj.intersection(clip) for row in json.loads(water)["features"]
                      if box(*(obj:=shape(row["geometry"])).bounds).intersects(clip)])
    projection = BASE["EQUAL_AREA"]
    public_coast = transform(projection,sea)
    wetted = [public_coast.buffer(-limit).covers(Point(*projection(*point))) for point in points]
    with TemporaryDirectory(prefix="d3c7egm96_") as tmp:
        gridfile = Path(tmp,"grid.tif")
        gridfile.write_bytes(geo)
        transformer = BASE["Transformer"].from_pipeline(f"+proj=vgridshift +grids={gridfile.as_posix()} +multiplier=1")
        _,_,z = transformer.transform(*points.T,np.zeros(len(points)),errcheck=True)
        del transformer
    ecef = np.column_stack(BASE["TO_ECEF"].transform(*points.T,z,errcheck=True))
    return ecef, z, wetted, [wp,gp]


def join_reference(center, reports):
    before=max((x for x in reports if x[0]<center),default=None)
    after=min((x for x in reports if x[0]>center),default=None)
    if before is None or after is None or abs(before[0]-center)>300 or abs(after[0]-center)>300:
        raise ValueError("Ground station does not bracket the radar within five minutes each side")
    return dict(bracketing_report_utc=[REF.iso(q[0]) for q in (before,after)],
                bracketing_minus_radar_seconds=[q[0]-center for q in (before,after)],
                bracketing_significant_wave_height_cm=[q[1] for q in (before,after)],
                bracketing_significant_wave_height_qc=[q[2] for q in (before,after)],
                valid_station_observations_in_fixed_query=len(reports), actual_per_packet_buoy_gps=False)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--geometry",type=Path,required=True)
    arg.add_argument("--signal",type=Path)
    opts = arg.parse_args()
    lock_bytes = (HERE/"prelock.json").read_bytes()
    lock = json.loads(lock_bytes)
    config = lock["controls"]
    sites = lock["sites"]
    geo = BASE["GEOD"]
    lookup = {name:[site["site_wgs84"],*[geo.fwd(*site["site_wgs84"],az,config["cardinal_geodesic_offset_metres"])[:2]
                  for az in config["bearings_degrees"]]] for name,site in sites.items()}
    reader = BASE["radio_metadata"]
    reader.__globals__["footprint"] = footprint
    with ThreadPoolExecutor(max_workers=6) as pool:
        cal = pool.submit(production)
        radio = {name:pool.submit(reader, site, lock) for name,site in sites.items()}
        raw = pool.submit(footprint,lock["source_raw_concept"],"IW")
        earth = pool.submit(water_and_heights,np.vstack(list(lookup.values())),config["shore_buffer_epsg6933_metres"])
        buoys = pool.submit(station_reports,lock)
        cfg = cal.result()
        measurements = {name:job.result() for name,job in radio.items()}
        _, product_region, product_proof = raw.result()
        positions, heights, sea, geography = earth.result()
        reports, proof = buoys.result()
    geometry, plans = {},{}
    for k,(name,site) in enumerate(sites.items()):
        m = measurements[name]
        points = lookup[name]
        if not all(m["ear"].covers(Point(*p)) and product_region.covers(Point(*p)) for p in points):
            raise ValueError("Station or directional control is not in the exact RAW and SLC Burst overlap")
        reasons = sea[k*5:(k+1)*5]
        if not reasons[0] or sum(reasons)<3:
            raise ValueError("A station and fewer than two associated controls meet the ocean mask")
        g,p = BASE["gate"](site,lock,m,cfg,positions[k*5:(k+1)*5],config)
        geometry[name] = g | dict(geoid_height_m=float(heights[k*5]), coast_eligible_station_and_controls=reasons,
                                  station_reference=join_reference(float(np.mean(p["times"])),reports[name]))
        plans[name] = p
    hypotheses = lock["independent_source"]["auxiliary_amets_b_station_coordinate_hypotheses"]
    anchor = sites["amets_b"]["site_wgs84"]
    comparators = {label:dict(in_parent=product_region.covers(Point(*position)),
                         in_exact_burst=measurements["amets_b"]["ear"].covers(Point(*position)),
                         displacement_from_archive_site_m=geo.inv(*anchor,*position)[2])
                   for label,position in hypotheses.items()}
    receipts = cfg["receipts"]+[product_proof,proof]+geography+[r for m in measurements.values() for r in m["receipts"]]
    transferred = sum(r["bytes"] for r in receipts)
    cap = lock["limits"]
    if transferred>cap["max_total_metadata_bytes"]:
        raise ValueError(f"Metadata budget exceeded ({transferred} bytes)")
    result = dict(prelock_sha256=sha256(lock_bytes).hexdigest(), inherited_measure_sha256=sha256(INHERITED.read_bytes()).hexdigest(),
                  geometry=geometry, amets_other_public_coordinate_hypotheses=comparators, documentation={
                  "published_tx_latch_s":cfg["documented_tx_latch_s"],"clock_and_sweep_externally_calibrated":False},
                  metadata_receipts=receipts,actual_metadata_bytes=transferred, operational_station_controls=2,
                  verified_independent_echo_class_count=0, scored_ship_count=0, whole_water_truth_km2=0)
    BASE["dump"](opts.geometry,result)
    if opts.signal is None:
        return
    per_block = min(700_000,cap["max_total_wire_echo_bytes"]//sum(len(q["jobs"]) for q in plans.values()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name:pool.submit(BASE["signal"],site,lock,plans[name],geometry[name],measurements[name],cfg["carrier"],per_block)
                for name,site in sites.items()}
        outputs = {name:j.result() for name,j in jobs.items()}
    budget = sum(r["bytes"] for science in outputs.values() for r in science["echo_proofs"])
    if not 0<budget<=cap["max_total_wire_echo_bytes"]:
        raise ValueError("Native material exceeded the fixed budget")
    BASE["dump"](opts.signal,result | dict(science=outputs,actual_echo_bytes=budget))


if __name__=="__main__":
    main()

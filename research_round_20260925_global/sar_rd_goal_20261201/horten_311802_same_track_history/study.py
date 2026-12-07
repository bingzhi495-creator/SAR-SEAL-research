"""Audit exact path-146 repeats in ASF and public NBS SLC without large downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from requests import RequestException
from scipy.optimize import brentq
from shapely.geometry import LineString, Point, box
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
SCOPED = HERE.parent
G = runpy.run_path(str(SCOPED/"horten_a8bd_092712_geometry"/"study.py"))
F = runpy.run_path(str(SCOPED/"horten_moss_311802_slc_ferry_controls"/"study.py"))
E = runpy.run_path(str(SCOPED/"horten_moss_entur_burst_backtest"/"probe.py"))
REF = G["REFERENCES"]
R = REF["_readers"]()
N = G["NATIVE"]
UTC = G["utc"]
PATH, BURST = 146,311802
DAYS = {
    "2026-12-06":("D","00B231","165321","165348","005787","24FB","379E","165319","165351",
                  "G4442601200-ASF","G4442601345-ASF"),
    "2026-11-30":("C","015236","165324","165351","010569","6AC3","DF9F","165321","165353",
                  "G4432976354-ASF","G4432976129-ASF"),
    "2026-11-24":("D","00AC24","165322","165349","005612","0372","6DF6","165319","165352",
                  "G4426775283-ASF","G4426775242-ASF"),
}
ROUTE = [("horten","moss",.5)]


def identifier(day,cfg,science):
    platform,take,t0,t1,absolute,slc,raw,p0,p1,*_=cfg
    date=day.replace("-","")
    name = f"S1{platform}_IW_{science}_{date}T"
    if science=="SLC__1SDV":
        return f"{name}{t0}_{date}T{t1}_{absolute}_{take}_{slc}"
    return f"{name}{p0}_{date}T{p1}_{absolute}_{take}_{raw}"


def read_cmr(id_):
    found,meta = G["GEO"]["observation_catalogue"](R.CMR,{"concept_id":id_})
    only, = found["items"]
    record = only["umm"]
    fields = {q["Name"]:q["Values"][0] for q in record["AdditionalAttributes"]}
    if int(fields["PATH_NUMBER"])!=PATH or fields["ASCENDING_DESCENDING"]!="ASCENDING" or fields["SUBSWATH_NAME"]!="IW1":
        raise ValueError("Wrong orbit, direction, or beam")
    actual = record["TemporalExtent"]["RangeDateTime"]
    polygons = record["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"]
    from shapely.geometry import Polygon
    p = [Polygon([(v["Longitude"],v["Latitude"]) for v in item["Boundary"]["Points"]]) for item in polygons]
    return {"id":id_,"granule":record["GranuleUR"],"path":int(fields["PATH_NUMBER"]),"utc":actual,
            "abs_burst_id":int(fields["BURST_ID_ABSOLUTE"]),"polarisation":fields["POLARIZATION"],"metadata":meta},unary_union(p)


def unpack(day,cfg):
    name = identifier(day,cfg,"SLC__1SDV")
    url = N["ROOT"]+f"fileServer/nbsArchive/S1{cfg[0]}/{day.replace('-','/')}/IW/{name}.zip"
    a = N["Archive"](url,cap=5_000_000)
    with ZipFile(a) as z:
        m, = [item for item in z.namelist() if item.endswith("manifest.safe")]
        manifest = z.read(m)
        root = ET.fromstring(manifest)
        resources = root.findall(".//{*}resource")
        mothers = {Path(node.get("name")).name for node in resources if node.get("role")=="Level-0 Product"}
        expected = identifier(day,cfg,"RAW__0SDV")+".SAFE"
        if expected not in mothers:
            raise ValueError(f"Expected exact documented Level-0 mother for {day}, got {mothers}")
        aux = {node.get("role"):Path(node.get("name")).name for node in resources
               if node.get("role") in ("AUX_CAL","AUX_INS","AUX_PP1")}
        orbit = [(n.get("type"),n.text) for n in root.findall(".//{*}relativeOrbitNumber")]
        if any(int(n)!=PATH for _,n in orbit) or not orbit:
            raise ValueError("Actual manifest relative orbit differs")
        software = [(n.get("name"),n.get("version")) for n in root.findall(".//{*}software")]
        entries = z.infolist()
        children = {}
        for pol in ("vh","vv"):
            token = f"-iw1-slc-{pol}-"
            xml, = [x for x in entries if Path(x.filename).parent.name=="annotation"
                    and token in x.filename and x.filename.endswith(".xml")]
            cal, = [x for x in entries if "/calibration/calibration-" in x.filename and token in x.filename]
            noise, = [x for x in entries if "/calibration/noise-" in x.filename and token in x.filename]
            scientific, = [x for x in entries if x.filename.endswith("/"+Path(xml.filename).stem+".tiff")]
            xb,cb,nb = [z.read(x) for x in (xml,cal,noise)]
            chart = G["GEO"]["selected"](ET.fromstring(xb),BURST)
            if chart is None:
                raise ValueError(f"Actual NBS {day} SLC lacks exact IW1 {BURST}")
            if scientific.compress_type!=0:
                raise ValueError("Expected stored scientific measurement member")
            offset = N["member_start"](a,scientific)
            children[pol] = {"xml":ET.fromstring(xb),"cal":ET.fromstring(cb),"noise":ET.fromstring(nb),"chart":chart,
                             "sizes":{"annotation":len(xb),"calibration":len(cb),"noise":len(nb)},
                             "member_args":{"measurement_data_outer_offset":offset,"measurement_bytes":scientific.file_size,
                                            "measurement_name":Path(scientific.filename).name}}
    return a,children,{"nbs_archive":url,"documented_L0_parents":sorted(mothers),
                         "auxiliary_production_inputs":aux,"relative_orbits":orbit,"software":software,
                         "manifest_sha256":sha256(manifest).hexdigest(),
                         "source_metadata_bytes":a.transferred}


def robust_point_sample(children, latlon, archive):
    proof = {}
    for pol,child in children.items():
        orbit,step,spacing,origin,_ = F["geometry"](child["xml"],child["chart"])
        chart = child["chart"]
        outcome = {}
        table = F["TIFF"](archive,child["member_args"],child["chart"])
        for anchor,lonlat in latlon.items():
            target = np.array(F["ECEF"].transform(*lonlat,0.0))
            objective = lambda t:float((orbit(t)-target) @ orbit(t,1))
            bounds = (-.5,(chart["height"]-1)*step+.5)
            if objective(bounds[0])*objective(bounds[-1])>0:
                outcome[anchor] = {"actual_valid":False}
                continue
            at = brentq(objective,*bounds)
            row,col = round(at/step),round((np.linalg.norm(orbit(at)-target)-origin)/spacing)
            h,w = child["chart"]["height"],child["chart"]["width"]
            if not 2<=row<h-2 or not 2<=col<w-2:
                outcome[anchor] = {"actual_valid":False}
                continue
            ca = child["chart"]
            if any(not 0<=ca["first_valid_sample"][i]<=col-2<=col+2<=ca["last_valid_sample"][i]
                   for i in range(row-2,row+3)):
                outcome[anchor] = {"actual_valid":False}
                continue
            y = row+table.first_burst_row
            def evaluate_lut(root,node_tag,key):
                rows = root.findall(f".//{node_tag}")
                lines = np.array([int(el.findtext("line")) for el in rows])
                if not len(lines):
                    return None
                if min(lines)>y or max(lines)<y:
                    raise ValueError("Actual calibration/noise line does not bracket focused measurement")
                samples = np.array([np.interp(col,np.fromstring(el.findtext("pixel"),sep=" "),
                                             np.fromstring(el.findtext(key),sep=" ")) for el in rows])
                return float(np.interp(y,lines,samples))
            calibration = evaluate_lut(child["cal"],"calibrationVector","sigmaNought")
            range_noise = evaluate_lut(child["noise"],"noiseRangeVector","noiseRangeLut")
            if range_noise is None:
                range_noise = evaluate_lut(child["noise"],"noiseVector","noiseLut")
            if calibration is None or calibration<=0:
                raise ValueError("Measured amplitude has no applicable calibration")
            plans = [(i,col-2,col+3) for i in range(y-2,y+3)]
            window = table.read_lines(plans)
            fractions = np.array([window[i][1] for i in range(y-2,y+3)],dtype=float)
            power = np.sum(fractions*fractions,axis=2)
            outcome[anchor] = {"actual_valid":True,"actual_nonzero_iq_samples":int(np.count_nonzero(power)),
                               "read_bytes":int(power.size*4),"sigma_nought_lut_available":True,
                               "local_range_noise_lut_available":range_noise is not None,
                               "sigma_nought_no_noise_correction_median_db":float(10*np.log10(np.median(power)/calibration**2))
                               if np.median(power)>0 else None}
        proof[pol] = outcome
    return proof


def actual_ferries(day,cfg,beg,end,area):
    prior = REF["_load_json"](REF["ET_DIR"]/"receipt.json",REF["ET_SHA"])
    quays = {label:[(v["longitude"],v["latitude"]) for v in group["quays"]]
             for label,group in prior["quays"].items()}
    terminals = {v["id"]:(label,v["longitude"],v["latitude"])
                 for label,group in prior["quays"].items() for v in group["quays"]}
    near = (day.replace("-","")+"1636",day.replace("-","")+"1711")
    def history():
        _,(meta,tracks)=R.kyst((cfg[1],near))
        return meta,tracks
    with ThreadPoolExecutor(12) as pool:
        ais=pool.submit(history)
        index,doc = E["read"](E["ENTUR"],query=E["INDEX"],variables=E["OP"]|{"serviceDate":day})
        ids=doc["data"]["estimatedVehicleJourneyKeysForCodespaceAndLine"]
        selected=[x for x in ids if abs((UTC(x["firstAimedDeparture"])-beg).total_seconds())<=2700]
        actual=list(pool.map(E["actual"],((day,ref) for ref in selected)))
        try:
            ais_evidence,tracks=ais.result()
            access = {"status":"actual_public_rows","AIS_rows_read":ais_evidence["position_rows_received"],
                      "AIS_metadata_bytes":ais_evidence["bytes"]}
        except (RequestException, AssertionError) as error:
            tracks = {}
            access = {"status":"bounded_ais_not_available","reason":type(error).__name__}
    exact_cross = 0
    positive = set()
    gaps = []
    inside_counts = 0
    for _,_,_,events in actual:
        departures=[(terminals[q][0],t) for q,kind,t in events if q in terminals and kind=="departure"]
        arrivals=[(terminals[q][0],t) for q,kind,t in events if q in terminals and kind=="arrival"]
        if len(departures)!=1 or len(arrivals)!=1:
            continue
        (start,a),(stop,b)=departures[0],arrivals[0]
        if start==stop or not a<=beg<=end<=b:
            continue
        exact_cross+=1
        options=R.pick_candidates(tracks,a,b,quays[start],quays[stop],90,350)
        if len(options)!=1:
            continue
        key,_=options[0]
        left=max((row for row in tracks[key] if row[0]<beg),default=None)
        right=min((row for row in tracks[key] if row[0]>end),default=None)
        if left is None or right is None:
            continue
        span=(right[0]-left[0]).total_seconds()
        times=(beg,beg+(end-beg)/2,end)
        if all(area.covers(Point(R.interpolate(left[1],right[1],(t-left[0]).total_seconds()/span))) for t in times):
            positive.add(key)
            gaps.append(span)
            inside_counts+=sum(beg<=r[0]<=end for r in tracks[key])
    return access | {"entur_queries":len(selected),"entur_actual_updates":sum(row[1] for row in actual),
            "full_burst_crossing_journeys":exact_cross,
            "unique_covered_AIS_positive_ferries":len(positive) if tracks else None,
            "AIS_fix_bracket_lengths_s":sorted(gaps),"AIS_actual_fixes_inside_burst":inside_counts,
            }


def run_day(item, sea, checkpoint):
    day,cfg=item
    with ThreadPoolExecutor(3) as pool:
        p = pool.submit(unpack,day,cfg)
        vv = pool.submit(read_cmr,cfg[-1])
        vh = pool.submit(read_cmr,cfg[-2])
        arc,children,meta = p.result()
        vv,vv_shape = vv.result()
        vh,vh_shape = vh.result()
    if vv["utc"]!=vh["utc"] or vv["abs_burst_id"]!=vh["abs_burst_id"]:
        raise ValueError("Official polarisation products disagree")
    print(day,"actual NBS parent and exact IW1 radiometric metadata validated",flush=True)
    sense = UTC(vh["utc"]["BeginningDateTime"])
    end = UTC(vh["utc"]["EndingDateTime"])
    deltas = {k:(c["chart"]["sensing_first"]-sense).total_seconds() for k,c in children.items()}
    labels = {k:c["chart"]["absolute_id"] for k,c in children.items()}
    if any(deltas.values()) or len(set(labels.values()))!=1 or any(
            not entry["granule"].startswith(f"S1_{BURST}_IW1_") or
            not entry["granule"].endswith(f"_{cfg[5]}-BURST") for entry in (vv,vh)):
        raise ValueError(f"Exact sensing time, relative burst key, chunk lineage or dual-pol NBS ID disagrees: {day}")
    rectangle = box(*map(float,R.BOX.split(",")))
    common = vv_shape.intersection(vh_shape).intersection(rectangle)
    proj = F["SEA"].utm32
    nominal_sea = transform(proj,common).intersection(sea).area/1e6
    prior = REF["_load_json"](REF["ET_DIR"]/"receipt.json",REF["ET_SHA"])
    quays = {label:[(q["longitude"],q["latitude"]) for q in detail["quays"]]
             for label,detail in prior["quays"].items()}
    mean = {label:tuple(np.mean(points,axis=0)) for label,points in quays.items()}
    official = {label:sum(common.covers(Point(p)) for p in points) for label,points in quays.items()}
    route = LineString([mean["Horten"],mean["Moss"]])
    anchor = {label:point for label,point in mean.items()}
    mid = route.interpolate(.5,normalized=True)
    anchor["civil_ferry_route_middle"]=(mid.x,mid.y)
    with ThreadPoolExecutor(2) as pool:
        ferry = pool.submit(actual_ferries,day,cfg,sense,end,common)
        # Test fixed anchor projection, TIFF strips and local radiometric availability with no vessel identity.
        measure = robust_point_sample(children,anchor,arc)
        independent = ferry.result()
    print(day,"fixed raster samples and independent witnesses complete",independent,flush=True)
    sampling = {}
    for pol,child in children.items():
        image = child["xml"].find("./imageAnnotation/imageInformation")
        fields = ("azimuthTimeInterval","rangePixelSpacing","azimuthPixelSpacing","incidenceAngleMidSwath")
        sampling[pol] = {k:float(image.findtext(k)) for k in fields if image.findtext(k) is not None}
        sampling[pol]["positive_valid_lines"]=sum(v>=0 for v in child["chart"]["first_valid_sample"])
        sampling[pol]["XML_bytes_read"]=child["sizes"]
    report = {"exact_public_SLC":meta,"asf_vh":vh,"asf_vv":vv,"common_N50_water_km2":nominal_sea,
            "actual_xml_minus_asf_sensing_start_s":deltas,
            "exact_NBS_absolute_ids":labels,"exact_NBS_absolute_id_agrees_ASF":all(x==vh["abs_burst_id"] for x in labels.values()),
            "official_fixed_quays_in_both_polygons":official,"fixed_quay_line_in_common_nominal_coverage":common.covers(route),
            "IW1_sampling":sampling,"true_focused_fixed_anchor_pixels":measure,"historical_civil_positive_opportunities":independent}
    if checkpoint is not None:
        with (checkpoint/f"progress_{day}.json").open("x",encoding="utf-8") as f:
            f.write(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    return report


def run(checkpoint=None):
    ports = ("3103_Moss","3901_Horten")
    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(F["sea_source"],ports))
    sea = unary_union([g for m,g in records])
    with ThreadPoolExecutor(3) as pool:
        target = dict(zip(DAYS,pool.map(lambda row:run_day(row,sea,checkpoint),DAYS.items()),strict=True))
    return {"relative_orbit":PATH,"orbit_direction":"ASCENDING","exact_subswath":"IW1","repeat_burst":BURST,
            "day_repeats":target,"read_new_raw_waveform_bytes":0,"formal_independent_scoreable_water_km2":0}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    opt=cli.parse_args()
    result=run(opt.checkpoint)
    with opt.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")


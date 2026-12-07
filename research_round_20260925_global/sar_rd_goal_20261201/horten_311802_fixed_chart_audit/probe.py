"""Read public chart features and compute their exposure on the locked Horten grid."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from shapely.geometry import LineString, Point, box
from shapely.ops import transform, unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / "horten_311802_blind_grid_geometry"
PAIR = PUBLIC / "horten_311802_dense_blind_grid"
WATER = PUBLIC / "horten_moss_311802_water_scope"
HTTP = PUBLIC / "horten_moss_kystverket_position_join" / "probe.py"
ARCGIS = "https://maps.kystverket.cloudgis.no/enterprise/rest/services/PROD/nfs_sistop_ekstern_prod/MapServer/"
WFS = "https://maps.kystverket.cloudgis.no/enterprise/services/PROD/nfs_sistop_ekstern_prod/MapServer/WFSServer"
TAKE_DATE = date(2026,12,6)
BBOX = "10.473,59.400,10.674,59.445"
MUNICIPALITIES = ("3103_Moss", "3901_Horten")
CONCEPTS = ("G4442601200-ASF","G4442601345-ASF")
LAYERS = {3:"light",4:"indirect_light",8:"racon",9:"fixed",10:"buoy",15:"sign"}
RADII = (120,200,240)
CATEGORIES = ("surveyed_fixed_aid","other_physical_structure","buoy","light_unresolved","floating_pontoon")


@dataclass(frozen=True)
class Feature:
    category: str
    geometry: object
    source: str
    evidence_period: str
    subtype: str
    survey_date: str | None
    last_update_date: str | None
    operational: bool | None
    explicit_valid_interval: bool
    object_key: str


def date_of(v):
    if isinstance(v, (int,float)) and v > 0:
        return datetime.fromtimestamp(v/1000,tz=timezone.utc).date()
    if isinstance(v,str) and v >= "1800":
        return date.fromisoformat(v[:10])
    return None


def evidence_period(survey):
    if survey is None:
        return "survey_not_supplied"
    if survey > TAKE_DATE:
        return "postdates_capture"
    return "2026_survey_before_capture" if survey.year == 2026 else "earlier_survey_before_capture"


def feature_record(category, geometry, source, subtype, survey, updated, operational, interval, key):
    return Feature(category,geometry,source,evidence_period(survey),subtype,
                   survey.isoformat() if survey else None, updated.isoformat() if updated else None,
                   operational,interval,key)


def navigation(layer, api):
    q = dict(f="json",where="1=1",geometry=BBOX,geometryType="esriGeometryEnvelope",inSR=4326,outSR=25832,
             outFields="*",
             resultRecordCount=300)
    meta,raw = api["fetch"](ARCGIS+str(layer)+"/query",params=q,limit=75_000)
    result = json.loads(raw)
    if result.get("exceededTransferLimit") or result.get("error") or meta["http"]!=200:
        raise ValueError(f"Incomplete official navigation point layer {layer}")
    assert result["spatialReference"]["wkid"] == 25832
    found = []
    for record in result["features"]:
        a = record["attributes"]
        survey = date_of(a.get("malt_dato"))
        updated = date_of(a.get("oppdatert_dato"))
        geom = Point(record["geometry"]["x"],record["geometry"]["y"])
        on = a.get("nfs_status") == "Operativ"
        interval = bool(a.get("gyldig_fra") or a.get("gyldig_til"))
        typ = a.get("type_id") or LAYERS[layer]
        code = a.get("sjomerke_nr")
        key = str(code or f"{layer}/{a['objectid']}")
        fixed = layer == 9 or (layer == 3 and a.get("fundament_type") == "Pillar")
        if fixed:
            category = "surveyed_fixed_aid" if on and survey and survey <= TAKE_DATE else "other_physical_structure"
        elif layer == 10 or (layer == 3 and "bøye" in typ.lower()):
            category = "buoy"
        else:
            category = "light_unresolved"
        found.append(feature_record(category, geom, "Kystverket",typ,survey,updated,on,interval,key))
    return layer,found,dict(query=meta, unfiltered_records=len(found))


def n50(location,water,api):
    meta,raw = api["fetch"](water["N50"]+location+"_25832_N50Kartdata_GML.zip",limit=2_600_000)
    if meta["http"] != 200:
        raise ValueError("Kartverket archive is unavailable")
    with ZipFile(BytesIO(raw)) as z:
        area, = [i for i in z.infolist() if "Arealdekke" in i.filename and i.filename.endswith(".gml")]
        build, = [i for i in z.infolist() if "BygningerOgAnlegg" in i.filename and i.filename.endswith(".gml")]
        assert max(area.file_size,build.file_size) <= 7_000_000
        sea_body = z.read(area)
        build_body = z.read(build)
    wet = unary_union([p for node in ET.fromstring(sea_body).findall(".//{*}Havflate")
                       for p in water["polygon_elements"](node)])
    root = ET.fromstring(build_body)
    found = []
    for kind in ("KaiBrygge","Molo","Pir","Flytebrygge"):
        for node in root.findall(f".//{{*}}{kind}"):
            line, = node.findall(".//{*}LineString")
            vals = list(map(float, line.findtext(".//{*}posList").split()))
            assert len(vals) >= 4 and len(vals)%2 == 0
            geometry = LineString(zip(vals[::2],vals[1::2]))
            assert 500_000 <= geometry.bounds[0] <= geometry.bounds[2] <= 700_000
            capture = date_of(node.findtext(".//{*}datafangstdato"))
            updated = date_of(node.findtext(".//{*}oppdateringsdato"))
            category = "floating_pontoon" if kind == "Flytebrygge" else "other_physical_structure"
            key = sha256(geometry.normalize().wkb).hexdigest()
            found.append(feature_record(category,geometry,"Kartverket N50",kind,capture,updated,None,False,key))
    proof = meta|dict(water_member_sha256=sha256(sea_body).hexdigest(),structures_member_sha256=sha256(build_body).hexdigest(),
                      water_member=area.filename,structures_member=build.filename,structure_records=len(found))
    return wet,found,proof


def current_chart():
    api = runpy.run_path(str(HTTP))
    water = runpy.run_path(str(WATER/"probe.py"))
    with ThreadPoolExecutor(8) as work:
        aids = [work.submit(navigation,layer,api) for layer in LAYERS]
        seas = [work.submit(n50,loc,water,api) for loc in MUNICIPALITIES]
        bursts = [work.submit(api["polygons"],cid) for cid in CONCEPTS]
        capabilities = work.submit(api["fetch"],WFS,params={"request":"GetCapabilities","service":"WFS"},limit=40_000)
        cap, body = capabilities.result()
        columns = [node.text for node in ET.fromstring(body).findall(".//{*}FeatureType/{*}Name")]
        if cap["http"]!=200 or not any("Fast_sj" in c for c in columns):
            raise ValueError("Kystverket published WFS taxonomy differs from the active point service")
        aids,seas,bursts = ([f.result() for f in stack] for stack in (aids,seas,bursts))
    project = water["utm32"]
    original_box = transform(project,box(*map(float,api["BOX"].split(","))))
    p0,p1 = (transform(project,unary_union(parts)) for _,parts in bursts)
    wet = original_box.intersection(p0).intersection(p1).intersection(unary_union([sea[0] for sea in seas]))
    prior = json.loads((WATER/"receipt.json").read_bytes())
    proof = dict(wfs=cap,wfs_feature_types=columns,point_layers={str(k):m for k,_,m in aids},
                 n50=[part[2] for part in seas], cmr=[meta for meta,_ in bursts])
    assert all(a["water_member_sha256"]==b["member_sha256"] for a,b in
               zip(proof["n50"],prior["sources"]["kartverket_n50_shore"],strict=True))
    assert abs(wet.area / 1e6 - prior["scopes"]["N50_water"]["area_km2"]) < 1e-6
    joined = {}
    for _,features,_ in aids:
        for obj in features:
            same = obj.source,obj.object_key
            if same not in joined or obj.category=="buoy":
                joined[same] = obj
    for _,features,_ in seas:
        for obj in features:
            joined.setdefault((obj.source,obj.object_key),obj)
    features = tuple(obj for obj in joined.values() if obj.geometry.distance(wet) <= max(RADII))
    return features,wet,proof


def exposure(grids,wet,features):
    wanted = {cat: [obj for obj in features if obj.category==cat] for cat in CATEGORIES}
    footprint = unary_union([box(r.easting_m-50,r.northing_m-50,r.easting_m+50,r.northing_m+50) for r in grids])
    full = unary_union([box(r.easting_m-50,r.northing_m-50,r.easting_m+50,r.northing_m+50)
                        for r in grids if r.is_full_water_cell])
    watery_grid = wet.intersection(footprint)
    assert abs(watery_grid.area / 1e6 - 21.094355062463546) < 1e-8
    assert abs(full.area / 1e6 - 19.44) < 1e-10
    centroids = [Point(r.easting_m,r.northing_m) for r in grids]
    out = {}
    for key,items in wanted.items():
        combined = unary_union([obj.geometry for obj in items])
        by_radius = {}
        for radius in RADII:
            close = combined.buffer(radius,quad_segs=32)
            after = [geometry.distance(combined)<=radius if not combined.is_empty else False
                     for geometry in centroids]
            by_radius[str(radius)] = dict(total_wet_km2=wet.intersection(close).area/1e6,
                                         evaluated_grid_wet_km2=watery_grid.intersection(close).area/1e6,
                                         full_wet_cells_area_km2=full.intersection(close).area/1e6,
                                         near_grid_centres=sum(after),far_grid_centres=len(after)-sum(after),
                                         near_full_wet_centres=sum(bool(yes and row.is_full_water_cell)
                                                                   for row,yes in zip(grids,after,strict=True)))
        summary = Counter(obj.evidence_period for obj in items)
        surveys = sorted(obj.survey_date for obj in items if obj.survey_date)
        updates = sorted(obj.last_update_date for obj in items if obj.last_update_date)
        out[key] = dict(records=len(items),geometry_types=dict(Counter(o.geometry.geom_type for o in items)),
                        record_sources=dict(Counter(o.source for o in items)),
                        location_on_official_water_records=sum(o.geometry.intersects(wet) for o in items),
                        operational_records=sum(o.operational is True for o in items),
                        explicit_valid_interval_records=sum(o.explicit_valid_interval for o in items),
                        pre_capture_survey_counts=dict(summary),survey_date_span=surveys[::max(1,len(surveys)-1)] if surveys else [],
                        latest_update=updates[-1] if updates else None,
                        category_types=dict(Counter(o.subtype for o in items)),distance_m=by_radius)
    return out


def apply_to_chart(consumer, *, grids=None):
    """Invoke consumer(features, context) without reading vessels or radar data."""
    all_public,wet,head = current_chart()
    if grids is None:
        planner = runpy.run_path(str(PAIR/"geometry.py"))
        selected = []
        planner["apply_to_grid"](lambda rows,_unused: selected.extend(rows))
        grids = selected
    grids = tuple(grids)
    if len(grids)!=2153:
        raise ValueError("Expected exactly the registered 2,153 independent 100 m grid centres.")
    data = exposure(grids,wet,all_public)
    context = dict(crs="EPSG:25832",radii_m=RADII,geometry=wet,exposure=data,
                   grid_count=len(grids),take_date=TAKE_DATE,heartbeat="historical_presence_unverified")
    consumer(all_public,context)
    return dict(sources=head,exposure=data,grid_count=len(grids),chart_features=len(all_public),
                clipped_official_sea_area_km2=wet.area/1e6, gridded_evaluated_water_area_km2=21.094355062463546,
                water_area_of_complete_cells_km2=19.44,ais_bytes=0,raw_echo_bytes=0,formal_scored_area_km2=0,
                protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = apply_to_chart(lambda _features,_context:None)
    args.output.write_bytes((json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())

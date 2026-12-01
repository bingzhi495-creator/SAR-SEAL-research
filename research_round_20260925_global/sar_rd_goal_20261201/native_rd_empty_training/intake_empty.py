"""Predeclared focused-SAR weak-background intake, independent of current model output.

Only the five earlier fit dates and 6/19 July calibration acquisitions. Within each
split, rank inside date x swath by a fixed SHA256 draw of the public chip identifier;
round-robin nonempty strata, capped at 120 and 50. Admit complete registered nominal
footprints disjoint from Natural Earth and GSHHG full land, with a represented
product/swath, empty XML, no upstream object (any confidence) inside, some valid
SAFE cells and positive measured original focused VH. No score, later-day list or
current object location is needed. A 200 m coast and reference clearance is diagnostic.
"""
from collections import Counter,defaultdict
import hashlib,io,json,os,re,sys,tarfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
import tifffile,zstandard
from shapely.geometry import Polygon,Point,box
from shapely.ops import transform
from shapely.strtree import STRtree

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
DATA=Path(os.environ["SAR_RD_DATA_ROOT"])
OUT=DATA/HERE.name
P=HERE.parent
sys.path[:0]=[str(P/"native_rd_crop_classification"),str(P/"native_rd_focus_transfer"),str(ROOT/"intake_local/geo_runtime"),str(ROOT/"tools_local"),str(ROOT)]
from prepare import polygons_source
from focus_inputs import source_image
from focused_ceiling.extract import Parts
from rc_geolocation import ChipGeometry
from make_searchable_sea import mask_from_reader,gshhg_layer,TO_DEGREES
from pyproj import Transformer
import shapefile

TRAIN=("20200407","20200421","20200511","20200514","20200630")
CAL=("20200706","20200719")
DAYS=TRAIN+CAL
CAPS={"train":120,"cal":50}
LABELS=ROOT/"intake_local/full_labels/train"

def read(p):return json.loads(p.read_bytes())

def counts(rows):
    per=defaultdict(Counter)
    for d,w in rows:per[d][w]+=1
    return per

def chart_maps(records):
    bounds=np.array([v["poly"].bounds for v in records.values()])
    ll=box(bounds[:,0].min()-.1,bounds[:,1].min()-.1,bounds[:,2].max()+.1,bounds[:,3].max()+.1)
    epsg=32600+int((ll.centroid.x+180)//6)+1
    proj=Transformer.from_crs(4326,epsg,always_xy=True).transform
    with ZipFile(ROOT/"geometry_local/ne_10m_land.zip") as ar:
        with shapefile.Reader(**{k:io.BytesIO(ar.read("ne_10m_land."+k)) for k in ("shp","shx","dbf")}) as f:
            ne=mask_from_reader(f,ll)
    with ZipFile(ROOT/"engineering_local/gshhg-shp-2.3.7.zip") as ar:
        gs=gshhg_layer(ar,"f",1,ll)
    return proj,[transform(proj,transform(TO_DEGREES,k)) for k in (ne,gs)]

def outlines():
    roster=read(LABELS/"patch_to_acquisition.json")["id_to_sar_product"]
    roster={str(k):prod for k,prod in roster.items() if prod.split("_")[5][:8] in DAYS}
    assert len(set(roster.values()))==7
    sources=polygons_source(ROOT/"engineering_local/SLCvalidation.csv",sorted(set(roster.values())))
    shapes={str(i["patch"]):tuple(i["native_shape"]) for i in read(ROOT/"chart_detection/charts_private/train/index_private.json") if str(i["patch"]) in roster}
    offered=defaultdict(dict);stats=defaultdict(Counter);used_footprints=set()
    for k,product in sorted(roster.items(),key=lambda x:int(x[0])):
        day=product.split("_")[5][:8];counter=stats[day];counter["publisher_chips"]+=1
        x=ET.parse(LABELS/f"DB_OPENSAR_VD_{k}.xml").getroot()
        assert x.findtext("SARData/SARProduct")==product
        if x.findall(".//List_of_ships/Ship"):continue
        assert x.findtext(".//Number_of_ships")=="0"
        counter["xml_empty"]+=1
        sw=x.findtext("SARData/SLCSwath")
        if (product,sw) not in sources:
            counter["entire_swath_without_upstream_records"]+=1;continue
        corners=x.find("ProcessingData/Corner_Coord")
        pts=np.column_stack([np.fromstring(corners.findtext(a),sep=" ") for a in ("Longitude","Latitude")])
        poly=Polygon(pts);assert poly.is_valid and pts.shape==(4,2)
        records,ids,tree=sources[product,sw]
        if len(tree.query(poly,predicate="covers")):
            counter["same_swath_reference_present"]+=1;continue
        identity=(product,sw,corners.findtext("SARData_Sample"),corners.findtext("SARData_Line"))
        if identity in used_footprints:
            counter["same_product_duplicate_footprint"]+=1;continue
        used_footprints.add(identity)
        geo=ChipGeometry.from_metadata(x,ROOT/"engineering_local/safe_annotations",shapes[k])
        valid=geo.valid(geo.pulse(np.arange(512))[:,None],np.arange(512)[None,:])
        if not valid.any():
            counter["safe_has_no_valid_cells"]+=1;continue
        offered[day][k]=dict(day=day,sw=sw,product=product,poly=poly,safe=float(valid.mean()))
    out={}
    for d,items in offered.items():
        proj,land=chart_maps(items);trees={}
        for k,v in items.items():
            p=transform(proj,v["poly"])
            if not all(g.disjoint(p) for g in land):
                stats[d]["mixed_land_or_map_disagreement"]+=1;continue
            group=(v["product"],v["sw"])
            if group not in trees:
                src=list(sources[group][0].values())
                trees[group]=STRtree([Point(*proj(r[0],r[1])) for r in src])
            rt=trees[group]
            v["coast200"]=all(p.distance(g)>200 for g in land)
            v["reference200"]=p.distance(rt.geometries[rt.nearest(p)])>200
            stats[d]["metadata_full_sea_empty_represented"]+=1;out[k]=v
    return out,stats

def get_images(items,stats):
    source=ROOT/"slc_local/range_cache/train/patches"
    parts=sorted(source.glob("*.bin"));assert sum(f.stat().st_size for f in parts)==3709705662
    missing=set(items);images={};maxerr=0.;pixel_err=0.
    with zstandard.ZstdDecompressor().stream_reader(Parts(parts),closefd=False) as zs,tarfile.open(fileobj=zs,mode="r|") as archive:
        for m in archive:
            match=re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff",Path(m.name).name)
            if not match or match[1] not in missing:continue
            k=match[1];missing.remove(k);raw=tifffile.imread(io.BytesIO(archive.extractfile(m).read()))
            if raw.shape!=(512,512) or raw.dtype!=np.complex64 or not np.isfinite(raw).all() or not raw.any():
                stats[items[k]["day"]]["invalid_focused_image"]+=1;continue
            view,p=source_image(raw);assert view.dtype==np.float32 and view.shape==(64,64)
            items[k]["focused_positive_fraction"]=float((p>0).mean())
            px=(raw.real.astype(float)**2+raw.imag.astype(float)**2)
            q=px.reshape(64,8,64,8).sum(axis=(1,3))/64
            test=(np.clip(10*np.log10(np.maximum(q/px.mean(),1e-12)),-24,24)/24).astype("f4")
            maxerr=max(maxerr,float(abs(view-test).max()));pixel_err=max(pixel_err,float(abs(px-p).max()/px.max()))
            images[k]=view
            if not missing:break
    for k in missing:stats[items[k]["day"]]["focused_member_missing"]+=1
    assert maxerr<1e-6 and pixel_err<1e-12
    return images,maxerr,pixel_err

def selection(keys,records,split):
    groups=defaultdict(list);days=TRAIN if split=="train" else CAL
    rank=lambda key: hashlib.sha256(("20261202-empty-focus-v1/"+key).encode()).digest()
    for k in keys:
        d=records[k]["day"]
        if d in days:groups[d,records[k]["sw"]].append(k)
    for gid in groups:groups[gid].sort(key=rank)
    chosen=[]
    for i in range(max(map(len,groups.values()),default=0)):
        for group in sorted(groups):
            if len(groups[group])>i and len(chosen)<CAPS[split]:chosen.append(groups[group][i])
    assert len(set(chosen))==len(chosen)==min(sum(map(len,groups.values())),CAPS[split])
    return chosen

def main():
    items,stats=outlines();images,err,perr=get_images(items,stats)
    chosen={s:selection(images,items,s) for s in CAPS};keys=chosen["train"]+chosen["cal"]
    assert set(chosen["train"]).isdisjoint(chosen["cal"])
    field=lambda k:np.array([items[i][k] for i in keys])
    splits=np.array(["train"]*len(chosen["train"])+["cal"]*len(chosen["cal"]))
    x=np.stack([images[i] for i in keys])
    target=OUT/"empty_focused.npz";stage=OUT/"empty_focused.building.npz"
    if not target.exists():
        np.savez_compressed(stage,key=np.array(keys),day=field("day"),swath=field("sw"),split=splits,x=x,
                     coast_clearance_200m=field("coast200"),reference_clearance_200m=field("reference200"),safe_fraction=field("safe"))
        stage.replace(target)
    with np.load(target,allow_pickle=False) as s:
        assert np.array_equal(s["x"],x) and np.array_equal(s["key"],keys) and set(s["day"])<=set(DAYS)
    report=dict(dates=stats,fit_dates=TRAIN,calibration_dates=CAL,strictly_earlier_acquisitions_only=True,
        input_only_published_complex_focused_VH=True,selection_cap=CAPS,selection_seed="20261202-empty-focus-v1",
        measured_available_by_day_swath=counts((items[i]["day"],items[i]["sw"]) for i in images),
        selected_by_day_swath=counts((items[i]["day"],items[i]["sw"]) for i in keys),
        per_split={s:dict(n=len(v),both_coasts_more_than_200m=sum(bool(items[k]["coast200"]) for k in v),
                       any_same_swath_reference_more_than_200m=sum(bool(items[k]["reference200"]) for k in v),
                       projected_rc_safe_support_at_least={str(t):sum(items[k]["safe"]>=t for k in v) for t in (.1,.5,.9)},
                       measured_focused_nonzero_fraction_at_least={str(t):sum(items[k]["focused_positive_fraction"]>=t for k in v) for t in (.1,.5,.9)},
                       measured_focused_nonzero_fraction_quantiles=list(map(float,np.quantile([items[k]["focused_positive_fraction"] for k in v],[0,.5,1]))),
                       safe_fraction_minimum=min((items[k]["safe"] for k in v),default=None)) for s,v in chosen.items()},
        focused_view_maximum_error_against_independent_power_average=err,maximum_relative_complex_power_disagreement=perr,
        membership_means_no_published_object_not_certified_empty_water=True)
    (HERE/"empty_admission.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":main()

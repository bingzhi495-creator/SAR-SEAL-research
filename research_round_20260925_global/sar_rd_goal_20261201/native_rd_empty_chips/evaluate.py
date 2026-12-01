"""Count frozen focused-only RD classifications on public chips with two independent empty inventories."""
from collections import Counter,defaultdict
from io import BytesIO
import json,os,re,sys,tarfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from shapely.geometry import Point,Polygon,box
from shapely.ops import transform
from shapely.strtree import STRtree

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["SAR_RD_RESEARCH_ROOT"])
DATA=Path(os.environ["SAR_RD_DATA_ROOT"])
CACHE=DATA/HERE.name
SITE=HERE.parent/"historical_site_replay"
sys.path.insert(0,str(SITE))
from predict_crop import load_model,prepare_input,scores
from footprints import footprint_flags_from_paths,in_convex_quad
from prepare import native_locations,polygons_source
from study import scan
scan.geolibs()
sys.path.insert(0,str(ROOT/"tools_local"))
import shapefile
from pyproj import Transformer
from make_searchable_sea import mask_from_reader,gshhg_layer,TO_DEGREES
from rc_geolocation import ChipGeometry

DAYS=("20200724","20200824","20200910")
CUT=.41456925868988037
LABELS=ROOT/"intake_local/full_labels/train"
WEIGHTS=DATA/"native_rd_bag_sar_transfer/derived"

def rd(path):return json.loads(path.read_bytes())
def put(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
def path_for(k):return LABELS/f"DB_OPENSAR_VD_{k}.xml"

def group_geometry(records):
    bounds=np.array([v["polygon"].bounds for v in records.values()])
    roi=box(bounds[:,0].min()-.2,bounds[:,1].min()-.2,bounds[:,2].max()+.2,bounds[:,3].max()+.2)
    assert roi.bounds[0]>-1 and roi.bounds[2]<8
    forward=Transformer.from_crs(4326,32631,always_xy=True).transform
    with ZipFile(ROOT/"geometry_local/ne_10m_land.zip") as archive:
        streams={k:BytesIO(archive.read("ne_10m_land."+k)) for k in ("shp","shx","dbf")}
        with shapefile.Reader(**streams) as f:ne=mask_from_reader(f,roi)
    with ZipFile(ROOT/"engineering_local/gshhg-shp-2.3.7.zip") as z:gs=gshhg_layer(z,"f",1,roi)
    return forward,[transform(forward,transform(TO_DEGREES,g)) for g in (ne,gs)]

def census():
    roster=rd(LABELS/"patch_to_acquisition.json")["id_to_sar_product"]
    roster={k:p for k,p in roster.items() if p.split("_")[5][:8] in DAYS}
    assert len(roster)==867 and len(set(roster.values()))==3
    sources=polygons_source(ROOT/"engineering_local/SLCvalidation.csv",sorted(set(roster.values())))
    shapes={str(v["patch"]):tuple(v["native_shape"]) for v in rd(ROOT/"chart_detection/charts_private/train/index_private.json") if str(v["patch"]) in roster}
    counts=defaultdict(Counter);rows={};coords={};near_trees={}
    for k,scene in sorted(roster.items(),key=lambda z:int(z[0])):
        d=scene.split("_")[5][:8];sw=None
        ct=counts[d];ct["all_published"]+=1
        xml=ET.parse(path_for(k)).getroot()
        assert xml.findtext("SARData/SARProduct")==scene
        objs=xml.findall(".//List_of_ships/Ship")
        if objs:continue
        assert xml.findtext(".//Number_of_ships")=="0"
        ct["xml_empty"]+=1;sw=xml.findtext("SARData/SLCSwath")
        corner=xml.find("ProcessingData/Corner_Coord")
        pts=np.column_stack([np.fromstring(corner.findtext(a),sep=" ") for a in ("Longitude","Latitude")]);poly=Polygon(pts)
        assert pts.shape==(4,2) and poly.is_valid and abs(poly.area-poly.convex_hull.area)<1.e-12
        own,ids,tree=sources.get((scene,sw),({},[],STRtree([])))
        if (scene,sw) not in coords:coords[scene,sw]=np.asarray([[own[i][0],own[i][1]] for i in ids]).reshape(-1,2)
        hits=tree.query(poly,predicate="covers")
        assert set(hits)==set(np.flatnonzero(in_convex_quad(pts,coords[scene,sw])))
        if len(hits):ct["source_has_reference_in_same_swath"]+=1;continue
        others=sum(len(t.query(poly,predicate="covers")) for (p,w),(_,_,t) in sources.items() if p==scene and w!=sw)
        ct["metadata_double_empty"]+=1
        if not ids:ct["entire_product_swath_has_no_catalogue_rows"]+=1
        g=ChipGeometry.from_metadata(xml,ROOT/"engineering_local/safe_annotations",shapes[k])
        t=g.pulse(np.arange(512))[:,None];c=np.arange(512)[None,:]
        valid=g.valid(t,c)
        assert valid.shape==(512,512)
        if not valid.any():ct["no_safe_cells"]+=1;continue
        rows[k]=dict(day=d,swath=sw,product=scene,polygon=poly,shape=shapes[k],others=others,safe_fraction=float(valid.mean()),represented=bool(ids))
    forward,lands=group_geometry(rows)
    for k,v in rows.items():
        poly=transform(forward,v["polygon"])
        key=(v["product"],v["swath"])
        if key not in near_trees:
            near_trees[key]=STRtree([Point(*forward(*p)) for p in coords[key]])
        tree=near_trees[key];closest=tree.nearest(poly)
        v["outside_buffer"]=bool(closest is not None and poly.distance(tree.geometries[closest])>200)
        v["both_sea_with_clearance"]=all(g.distance(poly)>200 for g in lands)
        status=[];ratio=[]
        for land in lands:
            status.append("sea" if land.disjoint(poly) else ("land" if land.covers(poly) else "mixed"))
            ratio.append(float(poly.intersection(land).area/poly.area))
        v["coasts"]=tuple(status)
        v["sea"]=("all_sea_both" if status==["sea","sea"] else "all_land_both" if status==["land","land"] else "entire_footprint_has_mixed_or_disagreed_land")
        assert not v["both_sea_with_clearance"] or v["sea"]=="all_sea_both"
    return rows,counts

def views_for(keys,records,counts):
    found=native_locations(ROOT,DATA);out={};seen=set();source_kind=Counter()
    def accept(k,raw,source):
        assert k not in seen;seen.add(k)
        assert raw.shape==records[k]["shape"] and len(raw)>=64 and raw.dtype==np.complex64 and raw.shape[1]==512
        if not np.isfinite(raw).all() or not np.any(raw):
            counts[records[k]["day"]]["invalid_signal"]+=1;return
        out[k]=prepare_input(raw,"rc-complex");source_kind[source]+=1
    for k in sorted(set(keys)&found.keys(),key=int):accept(k,np.load(found[k],mmap_mode="r",allow_pickle=False),"loose")
    missing=set(keys)-seen
    if missing:
        from scan_publisher_nonship import Snapshot
        import zstandard
        snap=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled");assert snap.total==snap.limit
        with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as zs,tarfile.open(fileobj=zs,mode="r|") as files:
            for member in files:
                q=re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(member.name).name)
                if q and q[1] in missing and member.isfile():
                    k=q[1];accept(k,np.load(BytesIO(files.extractfile(member).read()),allow_pickle=False),"archive")
                    missing.remove(k)
                    if not missing:break
    for k in set(keys)-seen:counts[records[k]["day"]]["raw_not_found"]+=1
    return out,source_kind

def counts_for(s,flag,idx):
    hits=s[idx]>=CUT;prior=~flag[idx]
    return dict(chips=int(idx.sum()),image_only_ship=int(hits.sum()),footprint_only_ship=int(prior.sum()),
        image_and_footprint_ship=int((hits&prior).sum()),history_flagged=int((~prior).sum()),
        positive_image_on_flagged=int((hits&~prior).sum()),image_score_q10_q50_q90=list(map(float,np.quantile(s[idx],[.1,.5,.9]))) if idx.any() else None)

def run():
    torch.set_num_threads(2)
    assert CUT==rd(SITE/"crop_calibration.json")["models"]["focused_expanded_uniform"]["with_footprint"]["locks"]["recall80"]
    records,counts=census()
    views,where=views_for(records,records,counts);keys=sorted(views,key=int)
    for k in keys:counts[records[k]["day"]]["valid_radar_and_safe_support"]+=1
    models,_=load_model(WEIGHTS,"expanded")
    score=scores(models,np.stack([views[k] for k in keys]))
    flags,_=footprint_flags_from_paths([path_for(k) for k in keys]);flag=flags["two_dates"]
    day=np.array([records[k]["day"] for k in keys]);classes=np.array([records[k]["sea"] for k in keys])
    water=np.array([records[k]["both_sea_with_clearance"] for k in keys]);safe=np.array([records[k]["safe_fraction"] for k in keys])
    far=np.array([records[k]["outside_buffer"] for k in keys]);noother=np.array([not records[k]["others"] for k in keys])
    represented=np.array([records[k]["represented"] for k in keys])
    coast_groups=np.array(["/".join(records[k]["coasts"]) for k in keys])
    groups={"all":np.ones(len(keys),bool),"all_sea_both":classes=="all_sea_both",
            "mixed_or_maps_disagree":classes=="entire_footprint_has_mixed_or_disagreed_land","all_land_both":classes=="all_land_both",
            "same_swath_elsewhere_has_records":represented,"no_upstream_rows_anywhere_in_swath":~represented,
            "all_sea_with_represented_swath":(classes=="all_sea_both")&represented,
            "all_sea_both_clearance_200m":water,"all_sea_ref_free_all_product_swaths":(classes=="all_sea_both")&noother,
            "all_sea_ref_clearance_200m":(classes=="all_sea_both")&far,
            "all_sea_both_200m_and_same_swath_ref_buffer_and_no_other_swath_ref":water&far&noother}
    def detail(sel):
        return dict(groups={n:counts_for(score,flag,sel&m) for n,m in groups.items()},
             coast_cross_counts=dict(Counter(coast_groups[sel])),also_no_ref_all_same_product_swaths=int((sel&noother).sum()),
             all_safe_cells_valid=int((sel&(safe==1)).sum()),
             safe_fraction_q0_q50_q100=[float(x) for x in np.quantile(safe[sel],[0,.5,1])])
    # Use the exact same frozen weights and cutoff on the previous 154 singleton windows.
    cohort=np.load(DATA/"native_rd_crop_classification/derived/cohort.npz")
    m=np.isin(cohort["day"],DAYS);target=cohort["y"][m].astype(bool);sday=cohort["day"][m]
    sscore=scores(models,cohort["x"][m]);skey=cohort["key"][m]
    sflag=footprint_flags_from_paths([path_for(k) for k in skey])[0]["two_dates"]
    baseline=rd(SITE/"crop_workpoints.json")["locks_results"]["focused_expanded_uniform"]["with_footprint"]["recall80"]
    singles={}
    for d in (*DAYS,"all"):
        scope=(sday==d) if d!="all" else np.ones(len(sday),bool)
        v={"ship":counts_for(sscore,sflag,scope&target),"nonship":counts_for(sscore,sflag,scope&~target)}
        assert v["ship"]["image_and_footprint_ship"]==baseline[d]["tp"] and v["nonship"]["image_and_footprint_ship"]==baseline[d]["fp"]
        singles[d]=v
    staged=CACHE/"empty.building.npz"
    np.savez_compressed(staged,key=np.array(keys),day=day,swath=np.array([records[k]["swath"] for k in keys]),view=np.stack([views[k] for k in keys]),score=score,flag=flag,
        sea=classes,coasts=coast_groups,water_clearance=water,safe=safe,same_swath_clearance=far,all_swaths_empty=noother,represented=represented)
    staged.replace(CACHE/"empty.npz")
    put("results.json",dict(fixed_cut=CUT,dates={d:detail(day==d) for d in DAYS},all=detail(np.ones(len(keys),bool)),
        admission=counts,actual_signal_sources=where,single_reference_replay=singles,
        raw_has_no_registered_object_is_a_weak_label=True,earlier_reference_date_count=5,model_fitted_only_on_focused=True,
        counts_are_chip_decisions_not_geographic_alarm_density=True))

if __name__=="__main__":run()

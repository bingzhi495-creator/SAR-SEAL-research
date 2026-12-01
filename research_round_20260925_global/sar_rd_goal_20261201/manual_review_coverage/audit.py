"""Join public file-level review flags to two named historic development products in aggregate."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point,Polygon,box
from shapely.ops import transform,unary_union
import zstandard

HERE=Path(__file__).resolve().parent
DAYS=("20200824","20200910")
HF="https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/e90a0c0465cfb8484b4f356ef968d976054f453a/"
GH="https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/"
CODE=GH+"pipeline/dvd_use_case/large_model/"
ROLE_FIELDS=("detect_lat","detect_lon","source","is_vessel","confidence")


def read(p):
    return json.loads(p.read_bytes())


def acquire(cache):
    urls={"card":HF+"README.md","filtered":HF+"yolo_dataset_filtered.csv","flags":CODE+"utilities/rc_labels.py",
          "copy":CODE+"scripts/filter_dataset.py","model_config":CODE+"config.yaml",
          "generate":CODE+"scripts/generate_yolo_labels.py","ship_filter":CODE+"utilities/filter_ships.py"}
    cache.mkdir(parents=True,exist_ok=True)
    session=requests.Session()
    session.auth=lambda r:r
    for name,url in urls.items():
        path=cache/(name+".txt")
        if not path.exists():
            with session.get(url,timeout=(10,40)) as response:
                response.raise_for_status()
                path.write_bytes(response.content)
    card=(cache/"card.txt").read_text(encoding="utf-8-sig").lower()
    assert all(x in card for x in ("manual review","offset","too small","highest-quality","yolo_dataset_filtered.csv"))
    assert re.search(r"^\s*is_vessel_filter:\s*True\s*$",(cache/"model_config.txt").read_text(encoding="utf8"),re.M)
    assert "is_vessel_filter=IS_VESSEL_FILTER" in (cache/"generate.txt").read_text(encoding="utf8")
    assert "s['is_vessel'] == is_vessel_filter" in (cache/"ship_filter.txt").read_text(encoding="utf8")
    program=(cache/"copy.txt").read_text(encoding="utf8")
    code=ast.parse(program)
    other=ast.parse((cache/"flags.txt").read_bytes())
    categories={}
    for n in other.body:
        if isinstance(n,ast.AnnAssign) and isinstance(n.value,ast.List):
            if n.target.id in ("labels_visible_on_rc_and_align","labels_visible_on_rc_and_align_partly"):
                categories[n.target.id]=ast.literal_eval(n.value)
    assert len(categories)==2
    # Evaluate the exact prefix expansion on strings only, with no external source execution.
    method=next(n for n in code.body if isinstance(n,ast.FunctionDef) and n.name=="build_allowed_prefixes")
    assert {"VV","VH","V"}.issubset({n.value for n in ast.walk(method) if isinstance(n,ast.Constant) and isinstance(n.value,str)})
    assert "labels_visible_on_rc_and_align + labels_visible_on_rc_and_align_partly" in program
    prefixes=defaultdict(set)
    for kind,values in categories.items():
        for label in values:
            m=re.fullmatch(r"VD_(\d+)_?(VV|VH|V)?",label)
            if not m:continue
            for pol in ([m[2]] if m[2] in ("VV","VH") else ["VV","VH"]):
                prefixes[(m[1],pol)].add("partial" if kind.endswith("partly") else "aligned")
    csvrows=defaultdict(set)
    with (cache/"filtered.txt").open(encoding="utf-8-sig",newline="") as f:
        tab=csv.DictReader(f)
        assert tab.fieldnames==["file_name","split"]
        for r in tab:
            if r["split"]!="train":continue
            m=re.fullmatch(r"DB_OPENSAR_(VV|VH)_VD_(\d+)\.png",r["file_name"])
            assert m and m[1] not in csvrows[m[2]]
            csvrows[m[2]].add(m[1])
    return csvrows,prefixes


def sources(root):
    # Only extract XML members identified by the two previously registered training-product rosters.
    products={}; roster={}; folders={}
    for day in DAYS:
        folder=root/"later_acquisitions"/day/"private"; reg=read(folder/"selection.json")
        products[day]=reg["product"];folders[day]=folder
        assert day in reg["product"]
        for i in reg["chart_ids"]:
            assert i not in roster
            roster[i]=day
    charts=defaultdict(dict)
    with (root/"engineering_local/train_labels.tar.zst").open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as decoded:
        with tarfile.open(fileobj=decoded,mode="r|") as t:
            for member in t:
                key=Path(member.name).stem.rsplit("_",1)[-1]
                if not member.isfile() or key not in roster:continue
                day=roster[key]
                obj=ET.parse(t.extractfile(member)).getroot()
                assert obj.findtext(".//SARProduct")==products[day] and key not in charts[day]
                charts[day][key]=obj
    assert sum(map(len,charts.values()))==len(roster)
    return charts,products,folders


def source_by_id(stream,product):
    rows=defaultdict(list)
    for r in csv.DictReader(stream):
        if r["SLC_product_identifier"]==product:rows[r["detect_id"]].append(r)
    table={}
    for key,entries in rows.items():
        assert len({tuple(r[col] for col in ROLE_FIELDS) for r in entries})==1
        table[key]=entries[0]
    return table


def run(data,root):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(root)
    os.environ["SAR_RD_DENSE_POLAR_ROOT"]=str(HERE.parent/"dense_polar_channels")
    sys.path.insert(0,str(HERE.parent/"dual_source_control"))
    import score as old
    old.prior.scan.geolibs()
    from grid import common
    from score_ground import xyz, mark_scene
    from evaluate import xyz as call_xyz
    from rasterio.features import geometry_mask
    from affine import Affine
    csvrows,prefix=acquire(data/HERE.name/"public_cache")
    charts,products,folders=sources(root)
    result={}
    base=read(HERE.parent/"dual_source_control/pooled.json")["searchable"]["models"]["position"]
    pooled_threshold=base["ranking"]["first_group_at_recall80"]["threshold"]
    pooled_break=Counter()
    for day in DAYS:
        product=products[day]; folder=folders[day]
        with (folder/"source.csv").open(encoding="utf-8-sig",newline="") as f: events=source_by_id(f,product)
        with (root/"engineering_local/SLCvalidation.csv").open(encoding="utf-8-sig",newline="") as f:
            primary=source_by_id(f,product)
        assert set(primary)==set(events)
        assert all(tuple(primary[k][c] for c in ROLE_FIELDS)==tuple(r[c] for c in ROLE_FIELDS) for k,r in events.items())
        byloc=defaultdict(set)
        def loc_key(lat,lon):
            return round(lat,12),round(lon,12)
        for k,r in events.items():byloc[loc_key(float(r["detect_lat"]),float(r["detect_lon"]))].add(k)
        max_geo_difference=0.
        reference_positions=np.array([(float(r["detect_lat"]),float(r["detect_lon"])) for r in events.values()])
        nearest_check=cKDTree(reference_positions)
        upstream_keys=list(events)
        footprint=[];xml_all=set();xml_sel=set();pols=Counter();flags=Counter();qa=Counter()
        xml_roles=Counter();sel_chart_counts=Counter()
        for key,obj in charts[day].items():
            selected=csvrows.get(key,set())
            pols["selected_files"]+=len(selected)
            pols["selected_charts"]+=bool(selected)
            pols["both_polarizations_selected"]+=len(selected)==2
            for pol in ("VV","VH"):
                modes=prefix.get((key,pol),set())
                which="+".join(sorted(modes)) or "neither"
                flags[("csv_selected" if pol in selected else "csv_not_selected")+"__"+which]+=1
            corner=obj.find(".//Corner_Coord")
            value=lambda name:np.fromstring(corner.findtext(name),sep=" ")
            lons,lats=value("Longitude"),value("Latitude")
            assert len(lons)==len(lats)==4 and list(value("SARData_Line")-value("SARData_Line")[0])==[0,0,511,511]
            polygon=Polygon(np.c_[lons,lats])
            assert polygon.is_valid and polygon.area>0
            if selected:footprint.append(polygon)
            ships=obj.findall(".//List_of_ships/Ship")
            count=obj.findtext(".//Number_of_ships")
            assert int(count)==len(ships)
            if selected:sel_chart_counts[str(len(ships))]+=1
            for ship in ships:
                lat=float(ship.findtext("Centroid_Position/Latitude"));lon=float(ship.findtext("Centroid_Position/Longitude"))
                matches=byloc[loc_key(lat,lon)]
                if len(matches)!=1:
                    qa["ambiguous_or_absent_xml_centre"]+=1;continue
                k=next(iter(matches));row=events[k]
                delta=max(abs(lat-float(row["detect_lat"])),abs(lon-float(row["detect_lon"])))
                assert delta<5e-14
                dist,pick=nearest_check.query((lat,lon),k=2)
                assert dist[0]<1e-13 and dist[1]>1e-9 and upstream_keys[pick[0]]==k
                max_geo_difference=max(delta,max_geo_difference)
                qa["bit_exact_float_centre"]+=int(delta==0)
                qa["xml_ship_entries"]+=1
                qa["name_matches_upstream_id"]+=ship.findtext("Name")==k
                qa["geographic_centre_inside_own_four_corner_footprint"]+=int(polygon.covers(Point(lon,lat)))
                s=ship.findtext("Is_Vessel") or ""
                conf=ship.findtext("Confidence") or ""
                match=s.lower()==row["is_vessel"].lower() and conf.upper()==row["confidence"].upper()
                if not match:
                    qa["xml_class_or_confidence_disagrees_with_source"]+=1
                    if selected:qa["of_which_in_selected_XML"]+=1
                    qa["mismatch__"+(s.lower() or "empty")+"__"+(row["is_vessel"].lower() or "empty")+"__"+
                       conf.upper()+"__"+row["confidence"].upper()]+=1
                xml_all.add(k)
                if selected:
                    xml_sel.add(k)
                    xml_roles[(s.lower() or "blank")+"__"+conf.upper()]+=1
                    bbox=ship.find("BoundingBox")
                    qa["selected_xml_entries_with_all_four_focused_box_fields"]+=int(bbox is not None and all(
                        bbox.findtext(name) not in (None,"") for name in ("Top","Left","Bottom","Right")))
        union=unary_union(footprint)
        _,_,water,_,grid,_,forward,inv=common(day)
        g20=grid*Affine.scale(2)
        nom_utm=transform(forward.transform,union)
        originals,joint0,aff,inv2,_=old.later_score.get_refs(day,data/"dense_later_replay"/day)
        assert aff==g20
        points=[]
        local={}
        for k,r in events.items():
            lat,lon=float(r["detect_lat"]),float(r["detect_lon"])
            pos=xyz(lat,lon); pt=Point(lon,lat)
            if not water.covers(pt):continue
            role="uncertain"
            if r["confidence"] in ("HIGH","MEDIUM") and r["is_vessel"] in ("True","False"):
                role="ship" if r["is_vessel"]=="True" else "nonship"
            col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            points.append((role,pos,row,col))
            local[tuple(pos)]=(k,role,"manual" in r["source"].lower(),union.covers(pt))
        assert {(role,tuple(pos)) for role,pos in originals}=={(role,tuple(pos)) for role,pos,_,_ in points}
        src=data/"dense_polar_channels"/day
        admitted=old.retained(points,src)
        def describe(rows):
            out=defaultdict(Counter)
            for role,pos,_,_ in rows:
                k,_,manual,inside=local[tuple(pos)];r=events[k]
                c=out[role]
                c["references"]+=1;c["with_human_discovery_source"]+=manual
                c["inside_selected_chart_polygon"]+=inside;c["named_in_any_XML"]+=k in xml_all
                c["named_in_selected_XML"]+=k in xml_sel
                c["named_and_human_source"]+=k in xml_sel and manual
                c["human_source__"+r["confidence"]]+=manual
                c[r["confidence"]+"__"+r["source"]]+=1
            return dict(out)
        area=0; covered=0; point_count=0
        for tile in old.get(src/"grid.json")["files"]:
            with np.load(src/tile) as z:
                r0,c0=z["offset"]; sr,sc,h,w=z["core"]
                m=z["domain"][sr:sr+h,sc:sc+w]
                area+=int(m.sum())
                if union.is_empty:continue
                gt=g20*Affine.translation(int(c0+sc),int(r0+sr))
                g=geometry_mask([nom_utm],m.shape,gt,invert=True)
                covered+=int((m&g).sum())
                if nom_utm.intersects(box(*(gt*(0,h)),*(gt*(w,0)))):
                    r,c=np.where(m)
                    x,y=gt*(c+.5,r+.5)
                    point_count+=int(shapely.intersects_xy(nom_utm,x,y).sum())
        assert point_count==covered
        report=read(HERE.parent/"dual_source_control"/f"scores_{day}.json")
        reference=report["models"]["position"]["searchable"]["ranking"]["first_group_at_recall80"]
        scope=report["scopes"]["searchable"]
        assert abs(area*.0004-scope["area_km2"])<1e-8 and Counter(k for k,*_ in admitted)==scope["roles"]
        dayrefs=[(role,pos) for role,pos,_,_ in admitted]
        tree=cKDTree(np.array([p for _,p in dayrefs]))
        with np.load(data/"dual_source_control"/f"{day}_calls.npz") as z: detector=z["position"]
        limits={}
        for tag,cut in (("daily",reference["threshold"]),("pooled",pooled_threshold)):
            ends=detector[detector[:,0]>=cut]
            calls=call_xyz(ends,inv2,aff)
            marked,merged=mark_scene(dayrefs,calls); assert merged==0
            counts=Counter(k for _,k in marked)
            if tag=="daily":assert counts==reference["breakdown"]
            else:pooled_break.update(counts)
            aggregate=Counter();distinct=set()
            for i,((_,kind),(_,p,_)) in enumerate(zip(marked,calls)):
                if kind not in ("explicit_nonship","unmatched"):continue
                near=[j for j in tree.query_ball_point(p,200) if dayrefs[j][0]=="nonship"]
                lat=np.rad2deg(np.arctan2(p[2],np.hypot(p[0],p[1])));lon=np.rad2deg(np.arctan2(p[1],p[0]))
                aggregate[kind+"__candidate_inside_selected_polygon"]+=int(union.covers(Point(lon,lat)))
                if kind=="unmatched":
                    assert not near;continue
                assert near
                rec=[local[tuple(dayrefs[j][1])] for j in near]
                brute=[local[tuple(q)] for what,q in dayrefs if what=="nonship" and np.dot(q-p,q-p)<=200**2]
                assert {a[0] for a in brute}=={a[0] for a in rec}
                aggregate["near_any_selected_XML_nonship"]+=any(a[0] in xml_sel for a in rec)
                aggregate["near_any_human_discovered_nonship"]+=any(a[2] for a in rec)
                aggregate["near_any_MEDIUM_nonship"]+=any(events[a[0]]["confidence"]=="MEDIUM" for a in rec)
                aggregate["near_any_nonship_in_selected_polygon"]+=any(a[3] for a in rec)
                aggregate["near_multiple_marked_nonships"]+=len(near)>1
                distinct.update(a[0] for a in rec)
            limits[tag]={"counts":counts,"category_coverage":aggregate,"distinct_nearby_nonships":len(distinct)}
        result[day]={"charts":len(charts[day]),"pol":pols,"author_script_lists_by_file":flags,
            "objects_per_selected_xml_distribution":sel_chart_counts,"selected_xml_entries_by_class_confidence":xml_roles,
            "xml_checks":qa,"max_joined_coordinate_discrepancy_degrees":max_geo_difference,
            "independent_xml_coordinate_join_rechecks":int(qa["xml_ship_entries"]),
            "independent_point_in_polygon_count":point_count,
            "original_water":describe(points),"effective_joint_water":describe(admitted),
            "grid_cells":area,"grid_cells_inside_selected_footprints":covered,"effective_area_km2":area*.0004,
            "effective_area_inside_selected_footprints_km2":covered*.0004,"alerts_at_frozen_rank":limits}
    assert pooled_break==base["ranking"]["first_group_at_recall80"]["breakdown"]
    (HERE/"coverage.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Both development products audited; original area and frozen high-recall markers reproduced.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    a=p.parse_args()
    run(a.data,a.project)

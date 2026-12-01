"""Audit archived OSPAR point releases and count chart coverage in historical research sea masks."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile
import argparse
import json
import re
import sys

import numpy as np
from openpyxl import load_workbook


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(value):
    return " ".join(value.replace("-", " ").casefold().split())


@dataclass
class Record:
    key: tuple
    point: tuple
    status: str
    category: str

    def fixed(self):
        return self.status == "operational" and self.category in {"fixed steel", "gravity based concrete"}


def layer(path):
    with ZipFile(path) as z:
        def member(ext):
            files = [n for n in z.namelist() if n.lower().endswith(ext)]
            assert len(files) == 1
            return z.read(files[0])
        shp, dbf, prj = member(".shp"), member(".dbf"), member(".prj")
    from pyproj import CRS
    assert CRS.from_wkt(prj.decode()).to_epsg() == 4326
    count, header, width = unpack_from("<IHH", dbf, 4)
    descriptors = [
        (dbf[j:j+11].split(b"\0")[0].decode(), dbf[j+16])
        for j in range(32,header-1,32)
    ]
    rows = []
    off = 100
    for i in range(count):
        number, words = unpack_from(">II", shp, off)
        assert number == i + 1 and words == 10 and unpack_from("<I", shp, off+8)[0] == 1
        x,y = unpack_from("<dd", shp, off+12)
        off += 8 + 2*words
        j = header + i * width
        assert dbf[j] == 32
        j += 1
        fields = {}
        for name,size in descriptors:
            fields[name] = dbf[j:j+size].decode("cp1252",errors="replace").strip()
            j += size
        assert -180 <= x <= 180 and -90 <= y <= 90
        key = tuple(normalized(fields[k]) for k in ("Country","ID","Name"))
        rows.append(Record(key,(x,y),normalized(fields["Current_st"]),normalized(fields["Category"])))
    assert off == len(shp)
    return rows


def eligible(rows):
    multiplicity = Counter(r.key for r in rows)
    return {r.key:r for r in rows if all(r.key) and multiplicity[r.key] == 1}


def compare(first,second):
    from pyproj import Geod
    geod = Geod(ellps="WGS84")
    a,b = eligible(first),eligible(second)
    keys = sorted(a.keys() & b.keys())
    stable = []
    all_d = []
    fixed_d = []
    for k in keys:
        distance = geod.inv(*a[k].point,*b[k].point)[2]
        all_d.append(distance)
        if a[k].fixed() and b[k].fixed():
            fixed_d.append(distance)
            if distance <= 200:
                stable.append(b[k])
    def shifts(items):
        d = np.asarray(items)
        return dict(total=len(d), above_1m=int((d>1).sum()),above_50m=int((d>50).sum()),
                    above_200m=int((d>200).sum()),above_1km=int((d>1000).sum()))
    return stable,dict(joint_unique_keys=len(keys),first_unique_key_only=len(set(a)-set(b)),
                       second_unique_key_only=len(set(b)-set(a)),all_displacements=shifts(all_d),
                       changed_category_or_status=sum((a[k].category,a[k].status)!=(b[k].category,b[k].status) for k in keys),
                       active_fixed_at_both=shifts(fixed_d),active_fixed_within_200m=len(stable))


def workbooks(cache,names):
    info={}
    for k in names:
        w=load_workbook(cache/(k+".xlsx"),read_only=True,data_only=True)
        sheet=w.active
        rows=iter(sheet.values)
        next(rows)
        nb=sum(1 for r in rows if any(x is not None for x in r))
        info[k]=dict(modified_property=w.properties.modified.isoformat(),nonempty_rows_after_header=nb)
        w.close()
    return info


def domain(project,cache,day):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import Transformer
    src=project/"later_acquisitions"/day/"private/water_ne.geojson"
    water=shape(read(src)["features"][0]["geometry"])
    forward=Transformer.from_crs(4326,32631,always_xy=True)
    sea=transform(forward.transform,water)
    bounds=np.asarray(sea.bounds)
    west,south=np.floor(bounds[:2]/20)*20-600
    east,north=np.ceil(bounds[2:]/20)*20+600
    cells=np.zeros((int((north-south)/20),int((east-west)/20)),dtype=bool)
    manifest=read(cache/"grid.json")
    for fname in manifest["files"]:
        r,c=map(int,re.fullmatch(r"(\d+)_(\d+)\.npz",fname).groups())
        with np.load(cache/fname,allow_pickle=False) as z:
            sr,sc,h,w=z["core"]
            assert tuple(z["offset"]+np.array([sr,sc]))==(r,c)
            cells[r:r+h,c:c+w]=z["domain"][sr:sr+h,sc:sc+w]
    assert cells.sum()==manifest["cells"] and abs(float(cells.sum())*.0004-manifest["area_km2"])<1e-8
    return sea,forward,west,north,cells,manifest


def overlap(records,dom):
    from shapely.geometry import Point
    sea,forward,west,north,cells,_=dom
    result=Counter(dict(nominal_point=0,valid_cell=0,within_200m_of_valid_center=0))
    if not records:
        return dict(result)
    for record in records:
        x,y=forward.transform(*record.point)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        result["nominal_point"] += int(sea.covers(Point(x,y)))
        cc=(x-west)/20
        rr=(north-y)/20
        col,row=int(np.floor(cc)),int(np.floor(rr))
        h,w=cells.shape
        if not (-12 <= row < h+12 and -12 <= col < w+12):
            continue
        if 0<=row<h and 0<=col<w and cells[row,col]:
            result["valid_cell"]+=1
        r0,r1=max(0,row-11),min(h,row+12)
        c0,c1=max(0,col-11),min(w,col+12)
        if r0>=r1 or c0>=c1:
            continue
        r,c=np.nonzero(cells[r0:r1,c0:c1])
        d2=(r+r0+.5-rr)**2+(c+c0+.5-cc)**2
        result["within_200m_of_valid_center"]+=int(np.any(d2<=100))
    return dict(result)


def main(project,data,cache,out):
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    releases=["2017v1","2019v1","2019v2","2021v1"]
    records={k:layer(cache/(k+".zip")) for k in releases}
    summaries=workbooks(cache,releases)
    for k,rows in records.items():
        summaries[k].update(vector_rows=len(rows),active_fixed=sum(r.fixed() for r in rows),
                            unique_complete_keys=len(eligible(rows)))
    pairs={}
    stable_sets={}
    for a,b in [("2019v1","2019v2"),("2019v2","2021v1"),("2017v1","2019v2"),("2017v1","2021v1")]:
        stable_sets[a,b],pairs[a+"_"+b]=compare(records[a],records[b])
    triple_keys=set.intersection(*[{r.key for r in stable_sets[a,b]} for a,b in
                                  [("2019v2","2021v1"),("2017v1","2019v2"),("2017v1","2021v1")]])
    sets={k+"_all":v for k,v in records.items()}
    sets.update({k+"_operational_fixed":[r for r in rows if r.fixed()] for k,rows in records.items()})
    sets["2019_to_2021_confirmed_both"]=stable_sets["2019v2","2021v1"]
    sets["2017_to_2021_confirmed_all_three"]=[r for r in sets["2019_to_2021_confirmed_both"] if r.key in triple_keys]
    all_days={}
    for day in ["20200824","20200910"]:
        dom=domain(project,data/"dense_later_replay"/day,day)
        ref=read(project/"multidate_dense_control"/("scores_"+day+".json"))["scopes"]["full_supported"]
        assert np.isclose(ref["area_km2"],dom[-1]["area_km2"])
        all_days[day]=dict(area_km2=dom[-1]["area_km2"],nominal_km2=dom[-1]["original_area_km2"],
                           valid_cells=dom[-1]["cells"],historical_reference_counts=ref["roles"],
                           registry_counts={k:overlap(v,dom) for k,v in sets.items()})
    out.write_text(json.dumps(dict(releases=summaries,comparisons=pairs,stable_across_three=len(triple_keys),
                                   dates=all_days),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["project","data","cache","out"]:
        p.add_argument("--"+name,required=True,type=Path)
    main(**vars(p.parse_args()))

"""Measure object-centred two-polarization contrast and replay the locked July reference identities."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from score_ground import geocode, xyz
from validation_miss_audit import reference, diagnose
from seam_context.pairs import gridmeta, valid_field

yy, xx = np.ogrid[-24:25, -24:25]
radius2 = xx**2 + yy**2
CORE = radius2 <= 49
RING = (radius2 >= 144) & (radius2 <= 576)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def locked_hits(events, day, scene, pieces, region, native, spec):
    base = ROOT / "rolling_proposals/expanded"
    thresholds = read(base/"selection.json")["thresholds"]
    official = read(base/day/"scores.json")["cases"]["ne"]["models"]["zero100"]
    args = SimpleNamespace(validation=native, safe=ROOT/"engineering_local/safe_annotations",
                           format="projected", predictions=base/day/"private/zero100.json")
    calls = geocode(args, region, pieces, expected_charts=len(spec["chart_ids"])).get(scene, [])
    result = {}
    for key, threshold in thresholds.items():
        used, _, checks = diagnose(events, [c for c in calls if c[0]>=threshold])
        published = official[key]["pooled"]
        assert threshold == published["threshold"]
        assert checks["benchmark_categories"] == published["breakdown"] and len(used) == published["tp"]
        result[key] = used
    return result


def index_events(source, events, scene):
    with source.open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.DictReader(stream))
    objects = {}
    identity = {}
    for row in rows:
        assert row["SLC_product_identifier"] == scene
        lat, lon = float(row["detect_lat"]), float(row["detect_lon"])
        key = (row["swath_index"], round(lat,7), round(lon,7))
        oid = row["detect_id"]
        assert identity.setdefault(key, oid) == oid
        pos = tuple(xyz(lat, lon))
        assert objects.setdefault(oid, pos) == pos
    event_index = {tuple(e["pos"]):i for i,e in enumerate(events)}
    assert len(event_index) == len(events) and len(set(objects.values())) == len(objects)
    active = {oid:event_index[p] for oid,p in objects.items() if p in event_index}
    assert len(active) == len(events)
    tree = cKDTree(np.array(list(objects.values())))
    isolated = {i for oid,i in active.items() if tree.query(objects[oid], k=2)[0][1]>200}
    return identity, active, isolated


def collect(day, keys, signal, scene, events, evidence):
    identity, active, isolated = index_events(evidence/"source.csv", events, scene)
    _, geos = gridmeta(day)
    vv_dir = ROOT/"early_dual_inputs/private/extra"/day/"vv"
    assert set(geos) == set(keys) == {p.stem for p in vv_dir.glob("*.npy")}
    candidates = defaultdict(list)
    status = {}
    for k in keys:
        meta = ET.parse(ROOT/"intake_local/full_labels/train"/f"DB_OPENSAR_VD_{k}.xml")
        assert meta.findtext("SARData/SARProduct") == scene
        swath = meta.findtext("SARData/SLCSwath")
        centres = []
        for obj in meta.findall(".//List_of_ships/Ship"):
            c = obj.find("Centroid_Position")
            lat, lon = (float(c.findtext(f)) for f in ("Latitude","Longitude"))
            oid = identity[(swath, round(lat,7), round(lon,7))]
            if oid not in active or events[active[oid]]["role"] == "uncertain":
                continue
            i = active[oid]
            y, x = [int(c.findtext("Scene_"+axis))-1 for axis in ("Line","Sample")]
            assert 0<=x<512 and 0<=y<512
            margin = min(y, 511-y, x, 511-x)
            status.setdefault(i, 0)
            if margin>=24:
                status[i] = 1
                centres.append((i,y,x,margin))
        if not centres:
            continue
        images = [np.load(folder/(k+".npy"), allow_pickle=False) for folder in (vv_dir,signal/"images")]
        if not all(a.shape==(512,512) and np.isfinite(a).all() and np.all(a>=0) for a in images):
            raise ValueError("Unexpected amplitude projection")
        common = valid_field(images[0],geos[k]) & valid_field(images[1],geos[k])
        focused = np.load(ROOT/"focused_ceiling/private"/day/"slc"/(k+".npy"),allow_pickle=False)
        if focused.shape!=(512,512) or np.any(focused<0) or not np.isfinite(focused).all():
            raise ValueError("Invalid matched focused amplitude")
        for i,y,x,margin in centres:
            window = np.s_[y-24:y+25,x-24:x+25]
            vals = contrasts(common[window], [image[window] for image in images])
            if vals is None:
                continue
            shared = common[window] & (focused[window]>0)
            three = contrasts(shared, [image[window] for image in [*images, focused]])
            candidates[i].append((margin,-int(k),vals,three))
    chosen = {i:max(opts,key=lambda v:v[:2]) for i,opts in candidates.items()}
    values = {i:v[2] for i,v in chosen.items()}
    focused_values = {i:v[3] for i,v in chosen.items() if v[3] is not None}
    excluded = {}
    for i,e in enumerate(events):
        if e["role"] != "uncertain" and i not in values:
            excluded[i] = {-1:"missing_chart_centroid",0:"too_close_to_edge",1:"insufficient_common_support"}[status.get(i,-1)]
    return values, excluded, isolated, focused_values


def contrasts(mask, images):
    core, ring = mask & CORE, mask & RING
    if not mask[24,24] or core.sum()<.9*CORE.sum() or ring.sum()<.9*RING.sum():
        return None
    values = []
    for amp in images:
        power = amp.astype(np.float64)**2
        values.append(float(10*np.log10(np.quantile(power[core],.95)/np.median(power[ring]))))
    return values


def common_focused(ids, data, triple):
    same = sorted(ids.intersection(triple))
    values = np.array([triple[i] for i in same]).reshape(-1,3)
    original = np.array([data[i] for i in same]).reshape(-1,2)
    vv, vh, slc = (values>=10).T
    both_weak = ~vv & ~vh
    return dict(dual_measured=len(ids.intersection(data)),triple_measured=len(same),
                changed_dual_threshold_status=int(np.any((values[:,:2]>=10)!=(original>=10),axis=1).sum()),
                median_db_vv_vh_focused=(np.median(values,axis=0).tolist() if len(values) else None),
                rd_both_weak=int(both_weak.sum()),rd_both_weak_focused_strong=int((both_weak&slc).sum()),
                rd_vh_weak_focused_strong=int((~vh&slc).sum()),rd_vh_strong_focused_weak=int((vh&~slc).sum()),
                focused_strong=int(slc.sum()))


def summarize(ids, values, excluded):
    measured = np.asarray([values[i] for i in sorted(ids) if i in values],dtype=float).reshape(-1,2)
    out = dict(reference_objects=len(ids), measured=len(measured),
               excluded=dict(Counter(excluded[i] for i in ids if i not in values)))
    assert out["measured"] + sum(out["excluded"].values()) == len(ids)
    out["median_db_vv_vh"] = np.median(measured,axis=0).tolist() if len(measured) else None
    out["categories"] = {}
    for threshold in (6,10,15):
        vv, vh = (measured>=threshold).T
        counts = {key:int(mask.sum()) for key,mask in
                  (("both_strong",vv&vh),("vv_only",vv&~vh),("vh_only",~vv&vh),("both_weak",~vv&~vh))}
        assert sum(counts.values()) == len(measured)
        out["categories"][str(threshold)] = counts
    return out


def run(day):
    evidence = ROOT/"third_development_footprint/additional"/day/"private"
    signal = ROOT/"third_development_signal/additional"/day/"private"
    spec = read(evidence/"selection.json")
    scene = spec["product"]
    water, = read(evidence/"water_ne.geojson")["features"]
    assert water["properties"]["product"] == scene
    region = {scene:prep(shape(water["geometry"]))}
    pieces = {str(f["properties"]["id"]):prep(shape(f["geometry"]))
              for f in read(evidence/"searchable.geojson")["features"]}
    events = reference(evidence/"source.csv",region)[scene]
    used = locked_hits(events, day, scene, pieces, region, signal/"native", spec)
    data, excluded, isolated, triple = collect(day,sorted(pieces),signal,scene,events,evidence)
    ship = {i for i,e in enumerate(events) if e["role"]=="ship"}
    nonship = {i for i,e in enumerate(events) if e["role"]=="nonship"}
    groups = {"all_ships":ship, "all_nonships":nonship}
    for point, matched in used.items():
        groups[point+"_ship_hit"] = matched
        groups[point+"_ship_miss"] = ship-matched
    subsets = (("all",ship|nonship),("isolated",isolated))
    dual = {sample:{name:summarize(ids & subset, data, excluded) for name,ids in groups.items()}
            for sample,subset in subsets}
    focused = {sample:{name:common_focused(ids & subset, data, triple) for name,ids in groups.items()}
               for sample,subset in subsets}
    return dual, focused


if __name__ == "__main__":
    results = {day:run(day) for day in ("20200706","20200719")}
    for i,name in enumerate(("counts","focused")):
        output = {day:pair[i] for day,pair in results.items()}
        (OUT/(name+".json")).write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")

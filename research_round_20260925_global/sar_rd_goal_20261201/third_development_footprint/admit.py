"""Select one complete published chip cohort by acquisition time and disjoint footprints."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def footprint(xml):
    corner = xml.find("ProcessingData/Corner_Coord")
    lat = list(map(float, corner.findtext("Latitude").split()))
    lon = list(map(float, corner.findtext("Longitude").split()))
    p = Polygon(zip(lon, lat))
    assert len(lat) == len(lon) == 4 and p.is_valid and p.area > 0
    return p


def training_role(xml, event_map):
    """Reconstruct the original positive and explicit nonship admission for the two early products only."""
    nonship = False
    for obj in xml.findall(".//List_of_ships/Ship"):
        c = obj.find("Centroid_Position")
        pos = f"{float(c.findtext('Latitude')):.7f},{float(c.findtext('Longitude')):.7f}"
        row = event_map[pos]
        if row["confidence"] not in ("HIGH", "MEDIUM"):
            continue
        if row["is_vessel"] is False:
            nonship = True
        if row["is_vessel"] is True:
            b = obj.find("BoundingBox")
            if b is not None:
                try:
                    x, y, u, v = np.clip(np.array([float(b.findtext(key)) for key in ("Left","Top","Right","Bottom")])-[1,1,0,0], 0, 512)
                except (TypeError,ValueError):
                    continue
                if u > x and v > y:
                    return "ship"
    return "nonship" if nonship else None


def safe_coverage(product):
    """Outer ring of each regular SAFE geolocation grid, including invalid burst margins."""
    parts = []
    for iw in (1, 2, 3):
        p = ROOT / "engineering_local/safe_annotations" / product / f"IW{iw}.xml"
        byrow = defaultdict(list)
        for point in ET.parse(p).findall(".//geolocationGridPoint"):
            byrow[int(point.findtext("line"))].append((int(point.findtext("pixel")),
                (float(point.findtext("longitude")), float(point.findtext("latitude")))))
        rows = [[xy for _,xy in sorted(byrow[k])] for k in sorted(byrow)]
        assert len(rows)>1 and len(set(map(len,rows))) == 1
        rim = rows[0] + [r[-1] for r in rows[1:-1]] + rows[-1][::-1] + [r[0] for r in rows[-2:0:-1]]
        poly = Polygon(rim)
        assert poly.is_valid and poly.area > 0
        parts.append(poly)
    return unary_union(parts)


def main():
    labels = ROOT / "intake_local/full_labels"
    maps = {s:load(labels/s/"patch_to_acquisition.json")["id_to_sar_product"] for s in ("train","val")}
    early = load(ROOT/"early_disjoint/admission.json")["training_products"]
    trained = {p.stem.split("_")[3] for p in (ROOT/"slc_local/train").glob("*_SLC_VH.tiff")}
    events = load(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    def xml(split,k):
        return ET.parse(labels/split/f"DB_OPENSAR_VD_{k}.xml").getroot()
    polys = {s:{k:footprint(xml(s,k)) for k in ids} for s,ids in maps.items()}
    dev = unary_union(list(polys["val"].values()))
    train_ids, roles = [], Counter()
    for k,scene in maps["train"].items():
        if scene not in early or k not in trained or polys["train"][k].intersects(dev):
            continue
        role = training_role(xml("train",k), events[scene])
        if role:
            train_ids.append(k)
            roles[role] += 1
    assert roles == {"ship":71,"nonship":23}
    assert dict(Counter(maps["train"][k] for k in train_ids)) == early
    training = unary_union([polys["train"][k] for k in train_ids])
    dev_products = sorted(set(maps["val"].values()))
    cutoff = min(s.split("_")[5] for s in dev_products)
    candidate = sorted((p for p in set(maps["train"].values()) if p.split("_")[5]>cutoff),
                       key=lambda p:(p.split("_")[5],p))
    assert len(candidate)==8 and len(polys["val"])==311 and len(dev_products)==2
    decision = []
    selected = None
    for s in candidate:
        ids = sorted((k for k,v in maps["train"].items() if v==s), key=int)
        product = unary_union([polys["train"][k] for k in ids])
        row = dict(product=s, n_chips=len(ids), touches_early_94=product.intersects(training),
                   touches_development_311=product.intersects(dev))
        decision.append(row)
        if selected is None and not row["touches_early_94"] and not row["touches_development_311"]:
            selected = (s, ids)
    report = dict(rule="earliest complete official OpenSAR training cohort after 2020-05-03 disjoint from both published chip unions",
                  ranked=decision, selected=None if selected is None else selected[0])
    if selected:
        s,ids = selected
        save(OUT/"private/selection.json",dict(product=s,chart_ids=ids))
        calibrators = load(ROOT/"early_disjoint/calibrate/result.json")["train_pairs"]
        cal = unary_union([polys["train"][str(v["train_chart_id"])] for v in calibrators])
        orbit = safe_coverage(s)
        dev_orbits = unary_union(list(map(safe_coverage,dev_products)))
        report["whole_safe_crosscheck"] = dict(full_selected_safe_touches_training94=orbit.intersects(training),
            full_selected_safe_touches_development311=orbit.intersects(dev),
            full_selected_safe_touches_development_safe=orbit.intersects(dev_orbits),
            full_selected_safe_touches_early_calibrators=orbit.intersects(cal),
            selected_published_chips_touch_early_calibrators=unary_union([polys["train"][k] for k in ids]).intersects(cal))
    save(OUT/"admission.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()

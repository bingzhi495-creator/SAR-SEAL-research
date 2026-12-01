"""Fit equal-weight point-appearance controls from five prior acquisitions and six anonymized historical sites."""
from collections import Counter
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from appearance import FIELDS, check, displacement, geometry, projected, sample

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = HERE / "private"
SOURCE = ROOT / "rolling_origin/private"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def centers_from_boxes(boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def match_events(truth, centers, boxes, scores, xml, latlon):
    lat, lon = latlon
    x, y = centers.T / 511.
    interp = np.column_stack([(1-y)*(1-x), (1-y)*x, y*x, y*(1-x)])
    clat, clon = interp @ lat, interp @ lon
    nodes = xml.findall(".//List_of_ships/Ship/Centroid_Position")
    if len(nodes) != len(truth):
        raise ValueError("Source supervision and focused boxes disagree")
    proposals = []
    for idx, (o, node) in enumerate(zip(truth, nodes)):
        if o["role"] not in ("ship", "nonship"):
            continue
        if o["confidence"] not in ("MEDIUM", "HIGH"):
            raise ValueError("Unknown source label confidence")
        a = np.asarray(o["box"])
        olat, olon = (float(node.findtext(t)) for t in ("Latitude", "Longitude"))
        dist = np.hypot(*displacement(olat, olon, clat-olat, clon-olon))
        inside = np.all((centers >= a[:2]) & (centers < a[2:]), axis=1) & (dist <= 200.)
        area_a = np.prod(a[2:]-a[:2])
        for j in np.flatnonzero(inside):
            b = boxes[j]
            both = np.maximum(np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]), 0).prod()
            iou = both / (area_a + np.prod(b[2:]-b[:2]) - both)
            proposals.append((-iou, -scores[j], j, o["event"], idx))
    used, events = set(), set()
    pairs = []
    for _, _, j, event, idx in sorted(proposals):
        if j not in used and event not in events:
            pairs.append((idx, j))
            used.add(j)
            events.add(event)
    return pairs


def local_rows():
    records = read(SOURCE / "train_records.json")
    proposals = read(SOURCE / "train_boxes.json")
    assert len(records) == 328 and len({r["scene"] for r in records}) == 5 and set(proposals) == {r["id"] for r in records}
    all_roles, matched, used, by_acq = Counter(), Counter(), Counter(), {}
    seen_events = set()
    data, roles, scales = [], [], []
    for row in records:
        key, scene, objects = row["id"], row["scene"], row["objects"]
        day = scene.split("_")[5][:8]
        if day >= "20200706":
            raise ValueError("Training acquisition after cutoff")
        if any((scene, o["event"]) in seen_events for o in objects):
            raise ValueError("Duplicate source event")
        seen_events.update((scene, o["event"]) for o in objects)
        preds = proposals[key]
        boxes = np.array(preds["boxes"], dtype=float).reshape(-1,4)
        cent = centers_from_boxes(boxes)
        xml = ET.parse(row["xml"]).getroot()
        scale, latlon = geometry(xml)
        scales.append(scale)
        pairs = match_events(objects, cent, boxes, preds["scores"], xml, latlon)
        all_roles.update(o["role"] for o in objects)
        matched.update(objects[i]["role"] for i,j in pairs)
        if not pairs:
            continue
        x, valid = sample(projected(SOURCE/"train_vv"/(key+".npy"), SOURCE/"train_vh"/(key+".npy")),
                          [cent[j] for i,j in pairs], scale)
        for (idx, _), vector, ok in zip(pairs, x, valid):
            if ok:
                role = objects[idx]["role"]
                data.append(vector)
                roles.append(role)
                used[role] += 1
                by_acq.setdefault(day, Counter())[role] += 1
    scale = np.asarray(scales)
    info = dict(charts=len(records), candidate_count=sum(len(v["scores"]) for v in proposals.values()),
                available_source_events=dict(all_roles), matched_unique_events=dict(matched),
                matched_but_incomplete_footprint=dict(matched-used), included_local_events=dict(used),
                used_by_acquisition=by_acq, native_col_row_m_and_cosine_quantiles=
                np.percentile(scale,[0,50,100],axis=0).tolist())
    return np.array(data), np.array(roles)=="ship", info


def outside():
    source = ROOT / "fixed_structure_appearance/private/seed_manifest.json"
    x, sites, observed = [], [], []
    for rec in read(source)["records"]:
        with np.load(source.parent / rec["path"], allow_pickle=False) as data:
            p = [data[k] for k in ("vv_sigma0_power", "vh_sigma0_power")]
            if any(a.shape != (97,97) for a in p):
                raise ValueError("Unexpected GRD dimensions")
            point, valid = sample(p, [[48,48]], (10,10,0))
        if not valid[0] or rec["acquisition_utc"] >= "2020-07-06" or rec["label_support"] not in ("point_only","diagnostic_unlabeled"):
            raise ValueError("External admission failed")
        x.append(point[0])
        sites.append(rec["site"])
        observed.append(rec["label_support"] == "point_only")
    sites, observed = np.array(sites), np.array(observed)
    assert len(set(sites))==6 and set(Counter(sites[observed]).values())=={2} and set(Counter(sites[~observed]).values())=={1}
    return np.array(x), sites, observed


def fit(local_x, y, external_x, k):
    p, n = y.sum(), (~y).sum()
    assert n>6 and p>0 and len(external_x)==2*k
    w = np.where(y, len(y)/2/p, len(y)/2/n*(1-k/n))
    x = np.concatenate([local_x, external_x])
    label = np.r_[y, np.zeros(len(external_x), bool)]
    weights = np.r_[w, np.full(len(external_x), len(y)/(4*n))]
    assert np.allclose([weights[label].sum(),weights[~label].sum()],len(y)/2)
    clf = LogisticRegression(C=.05, solver="liblinear", max_iter=1000, random_state=43)
    clf.fit(x, label, sample_weight=weights)
    return clf, dict(ship_weight=weights[label].sum(), total_nonship_weight=weights[~label].sum(),
                     external_nonship_weight=weights[len(y):].sum(), total=weights.sum())


def descriptive(v):
    return dict(n=len(v), min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)))


def run():
    audit = check()
    x, y, info = local_rows()
    ext, sites, active = outside()
    scaler = StandardScaler().fit(x)
    local, external = scaler.transform(x), scaler.transform(ext)
    controls, weights = {}, {}
    for label, mask in (("local", np.zeros(len(ext), bool)), ("external", active)):
        controls[label],weights[label] = fit(local, y, external[mask],len(set(sites[mask])))
    LOCAL.mkdir(parents=True, exist_ok=True)
    joblib.dump((scaler, controls), LOCAL/"heads.joblib")
    base, added = [controls[k].predict_proba(external)[:,1] for k in ("local","external")]
    held = np.zeros(len(ext))
    for s in np.unique(sites):
        rows = (sites != s) & active
        head, _ = fit(local, y, external[rows], 5)
        held[sites==s] = head.predict_proba(external[sites==s])[:,1]
    diagnostics = {}
    for name, mask in (("in_service",active),("after_removal_unlabeled",~active)):
        diagnostics[name] = dict(local=descriptive(base[mask]), external=descriptive(added[mask]),
            held_site_minus_local=descriptive((held-base)[mask]), all_sites_fit_minus_local=descriptive((added-base)[mask]),
            site_mean_ship_score_lower_when_held=sum(bool(np.mean((held-base)[(sites==s)&mask])<0) for s in set(sites)))
    save(HERE/"training.json", dict(features=FIELDS, train=info, weights=weights, checks=audit, external_sites=6,
         in_service=12, unlabeled_after_removal=6, external_diagnostics=diagnostics,
         abs_z_above_3_by_field_on_12_inservice=dict(zip(FIELDS, (np.abs(external[active])>3).sum(0).tolist()))))
    print(info["included_local_events"], weights, flush=True)


if __name__ == "__main__":
    run()

"""Admit single-reference VH chips and construct full-aperture Doppler x slant-range power."""
import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from scipy.fft import fft, fftshift
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

DAYS = ("20200407", "20200421", "20200511", "20200514", "20200630", "20200706", "20200719", "20200724", "20200824", "20200910")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def polygons_source(path, products):
    # Only allowlisted product lines leave the ordinary public upstream catalogue.
    args = ["rg", "--no-heading", "--no-filename", "-F"]
    for name in products:
        args.extend(["-e", "," + name + ","])
    result = subprocess.run(args + [str(path)], encoding="utf-8", check=True, capture_output=True)
    with path.open(encoding="utf-8-sig") as f:
        header = f.readline()
    records = defaultdict(dict)
    for r in csv.DictReader(StringIO(header + result.stdout)):
        product = r["SLC_product_identifier"]
        assert product in products
        state = (float(r["detect_lon"]), float(r["detect_lat"]), r["is_vessel"].lower(), r["confidence"].upper())
        group = records[product, r["swath_index"]]
        if r["detect_id"] in group:
            assert state == group[r["detect_id"]]
        group[r["detect_id"]] = state
    return {k: (v, list(v), STRtree([Point(z[0], z[1]) for z in v.values()])) for k, v in records.items()}


def census(root):
    sys.path.insert(0, str(root))
    from rc_geolocation import ChipGeometry, _annotation
    labels = root / "intake_local/full_labels/train"
    roster = read(labels / "patch_to_acquisition.json")["id_to_sar_product"]
    products = set(roster.values())
    assert {s.split("_")[5][:8] for s in products} == set(DAYS) and len(roster) == 2671
    spatial = polygons_source(root / "engineering_local/SLCvalidation.csv", products)
    reference = read(root / "engineering_local/train_val_event_map.json")["events_by_product"]
    shapes = {str(r["patch"]): tuple(r["native_shape"]) for r in read(root / "chart_detection/charts_private/train/index_private.json")}
    assert set(shapes) == set(roster)
    groups = defaultdict(Counter)
    admitted = {}
    for k, scene in sorted(roster.items(), key=lambda z: int(z[0])):
        day = scene.split("_")[5][:8]
        counts = groups[day]
        counts["published"] += 1
        xml = ET.parse(labels / f"DB_OPENSAR_VD_{k}.xml").getroot()
        assert xml.findtext("SARData/SARProduct") == scene
        objs = xml.findall(".//List_of_ships/Ship")
        if len(objs) != 1:
            counts["xml_empty" if not objs else "xml_multiple"] += 1
            continue
        obj, = objs
        c = obj.find("Centroid_Position")
        lat, lon = float(c.findtext("Latitude")), float(c.findtext("Longitude"))
        ref = reference[scene][f"{lat:.7f},{lon:.7f}"]
        cls = ref["is_vessel"]
        if ref["confidence"] not in ("HIGH", "MEDIUM") or cls is None:
            counts["single_unknown_or_low"] += 1
            continue
        sw = xml.findtext("SARData/SLCSwath")
        rows, ids, tree = spatial[scene, sw]
        corner = xml.find("ProcessingData/Corner_Coord")
        pl = Polygon(np.column_stack([np.fromstring(corner.findtext(t), sep=" ") for t in ["Longitude", "Latitude"]]))
        assert pl.is_valid
        hits = {ids[i] for i in tree.query(pl, predicate="covers")}
        if hits != {ref["detect_id"]}:
            counts["single_polygon_conflict"] += 1
            continue
        upstream = rows[ref["detect_id"]]
        assert upstream[2] == str(cls).lower() and upstream[3] == ref["confidence"]
        geom = ChipGeometry.from_metadata(xml, root / "engineering_local/safe_annotations", shapes[k])
        row = float(c.findtext("Scene_Line")) - 1
        col = float(c.findtext("Scene_Sample")) - 1
        t = geom.pulse(row)
        if not geom.valid(t, col):
            counts["single_invalid_physical_center"] += 1
            continue
        safe = _annotation(geom.safe_path)
        assert safe.findtext(".//adsHeader/polarisation") == "VH"
        prf = float(safe.findtext(".//prf"))
        spacing = float(safe.findtext(".//rangePixelSpacing"))
        margin = min(row, col, 511-row, 511-col)
        counts["pre_signal_ship" if cls else "pre_signal_nonship"] += 1
        admitted[k] = dict(day=day, label=int(cls), event=ref["detect_id"], margin=float(margin),
            shape=shapes[k], prf=prf, spacing=spacing, swath=sw, lat=lat, lon=lon)
    return groups, admitted


def rd_view(z):
    if z.dtype != np.complex64 or z.shape[1] != 512 or not np.isfinite(z).all() or not np.any(z):
        return None
    h = len(z)
    spec = fftshift(fft(z.astype(np.complex128), axis=0, norm="ortho"), axes=0)
    p = np.abs(spec)**2
    signal = np.square(np.abs(z.astype(np.complex128))).sum(axis=0)
    err = np.linalg.norm(p.sum(axis=0)-signal) / np.linalg.norm(signal)
    # Independent direct DFT at an off-centre frequency and range sample as a phase-sensitive check.
    shift_f = fftshift(np.fft.fftfreq(h))
    j, c = h//3, 205
    direct = np.dot(np.exp(-2j*np.pi*shift_f[j]*np.arange(h)), z[:,c])/np.sqrt(h)
    derr = abs(direct-spec[j,c])/max(np.linalg.norm(z[:,c]), 1.e-30)
    assert err < 1.e-11 and derr < 1.e-10
    db, intensity = pool_rd_power(p)
    return db, intensity, float(err), float(derr)


def pool_rd_power(p):
    """Model input from fftshift-ordered, linear Doppler-by-range power."""
    if p.ndim != 2 or p.shape[0] < 64 or p.shape[1] != 512 or np.iscomplexobj(p):
        raise ValueError("Expected linear power, Doppler rows (at least 64) by 512 slant-range columns.")
    if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) <= 0:
        raise ValueError("Expected finite nonnegative linear power with nonzero energy.")
    p = p.astype(np.float64, copy=False)
    shift_f = fftshift(np.fft.fftfreq(len(p)))
    bins = np.floor((shift_f + .5)*64).astype(int).clip(0,63)
    cut = np.r_[0, np.flatnonzero(np.diff(bins))+1]
    assert len(cut) == 64
    view = (np.add.reduceat(p,cut,axis=0) / np.bincount(bins)[:,None]).reshape(64,64,8).mean(axis=2)
    total = view.sum()
    count = int(np.ceil(.01*view.size))
    intensity = np.partition(view.ravel(), -count)[-count:].sum()/total
    db = np.clip(10*np.log10(np.maximum(view/view.mean(), 1.e-12)), -24, 24)/24
    return db.astype("f4"), float(intensity)


def native_locations(root, data):
    dirs = [root / p for p in ["intake_local/full_training/train", "intake_local/full_training/publisher_nonship/train",
            "intake_local/train", "intake_local/publisher_nonship/train", "third_development_signal/private/native",
            "third_development_signal/additional/20200514/private/native"]]
    dirs += [(root / ("third_development_signal/additional" if d in DAYS[5:7] else "later_acquisitions") / d / "private/native") for d in DAYS[5:]]
    dirs += [data / "subaperture_comparison/private/native"]
    found = {}
    for folder in dirs:
        for f in folder.glob("*-vh-*-VD_*_rescaled.npy"):
            found.setdefault(f.name.split("-VD_")[-1].split("_")[0],f)
    return found


def main(root, data, cache, output):
    groups, info = census(root)
    found = native_locations(root, data)
    views = {}
    def accept(k, raw):
        assert raw.shape == info[k]["shape"]
        views[k] = rd_view(raw)
    for k in info.keys() & found.keys():
        accept(k, np.load(found[k], mmap_mode="r", allow_pickle=False))
    missing = set(info) - set(views)
    archive_missing = len(missing)
    if missing:
        import zstandard
        from scan_publisher_nonship import Snapshot
        snap = Snapshot(root / "intake_local/range_cache/train/range_compressed_rescaled")
        assert snap.limit == snap.total
        with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as stream, tarfile.open(fileobj=stream, mode="r|") as tf:
            for m in tf:
                mt = re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy", Path(m.name).name)
                if not mt or mt[1] not in missing:
                    continue
                k = mt[1]
                accept(k, np.load(BytesIO(tf.extractfile(m).read()), allow_pickle=False))
                missing.remove(k)
                if not missing:
                    break
    assert set(info) == set(views)
    keyed = defaultdict(list)
    for k, row in info.items():
        ct = groups[row["day"]]
        if views[k] is None:
            ct["missing_signal"] += 1
        else:
            keyed[row["day"], row["event"]].append(k)
    use = []
    for (day, _), keys in keyed.items():
        k = min(keys,key=lambda z: (-info[z]["margin"], int(z)))
        ct = groups[day]
        ct["duplicate_event_discarded"] += len(keys)-1
        ct["accepted_ship" if info[k]["label"] else "accepted_nonship"] += 1
        use.append(k)
    use.sort(key=lambda k: (info[k]["day"], int(k)))
    def col(n):
        return np.array([info[k][n] for k in use])
    np.savez_compressed(cache/"cohort.npz", key=np.array(use), day=col("day"), y=col("label"), swath=col("swath"),
        lat=col("lat"), lon=col("lon"), x=np.stack([views[k][0] for k in use]), power=np.array([views[k][1] for k in use]))
    stat = {}
    for d in DAYS:
        rows = [info[k] for k in use if info[k]["day"] == d]
        def extent(arr):
            return [float(min(arr)), float(max(arr))] if arr else []
        stat[d] = dict(counts=dict(groups[d]), pulse_count_range=extent([z["shape"][0] for z in rows]),
            prf_hz=extent([z["prf"] for z in rows]), doppler_spacing_hz=extent([z["prf"]/z["shape"][0] for z in rows]),
            slant_range_spacing_m=extent([z["spacing"] for z in rows]))
    checked = [v for v in views.values() if v]
    save(output, dict(dates=stat, candidates_signal_read=len(views), from_local_array=len(views)-archive_missing,
        from_local_train_archive=archive_missing, included_unique_events=len(use), max_column_parseval_relative_rms=max(v[2] for v in checked),
        max_direct_dft_difference_over_column_norm=max(v[3] for v in checked)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["study", "data", "cache", "output"]:
        p.add_argument("--"+k, type=Path, required=True)
    a=p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    main(a.study, a.data, a.cache, a.output)

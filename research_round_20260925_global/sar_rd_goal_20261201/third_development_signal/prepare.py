"""Extract a complete, preselected official training acquisition and independently project VH power."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from xml.etree import ElementTree as ET

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
for path in (STUDY, STUDY / "local_rd_input", STUDY / "power_rd_projection"):
    sys.path.insert(0, str(path))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def selected(manifest):
    obj = read(manifest)
    scene = obj["product"]
    ids = list(map(str, obj["chart_ids"]))
    if not re.fullmatch(r"S1[AB]_IW_SLC__1SDV_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[A-F0-9]+_[A-F0-9]+",scene):
        raise ValueError("Unexpected acquisition identifier")
    if not ids or len(ids) != len(set(ids)) or any(re.fullmatch(r"\d+", key) is None for key in ids):
        raise ValueError("Need all unique numeric chart IDs")
    return scene, set(ids)


def header(path):
    from bridge import headers
    root = None
    with path.open("rb") as stream:
        for action, node in ET.iterparse(stream, events=("start", "end")):
            if root is None:
                root = node
            if action == "end" and node.tag == "Corner_Coord":
                return root.findtext("SARData/SARProduct"), headers(root)
    raise ValueError("Acquisition header missing")


def extract(a):
    import zstandard
    from acquire_positive import write_atomic
    from scan_publisher_nonship import Snapshot
    requests = {}
    all_ids = set()
    for selection_path, destination in [(a.selection, a.out)] + list(a.extra_selection_out or []):
        scene, ids = selected(selection_path)
        if scene in requests or all_ids & ids:
            raise ValueError("Requested acquisitions or chip rosters overlap")
        requests[scene] = (ids, destination)
        all_ids.update(ids)
    if set(requests) & set(read(a.study / "early_disjoint/admission.json")["training_products"]):
        raise ValueError("A source acquisition used for the 94-image detector cannot be the new evaluation acquisition")
    early = read(a.study / "early_disjoint/calibrate/result.json")
    if not early["repeats_original"] or early["admission"]["eligible"] != 5:
        raise ValueError("Missing early-only geometry calibration")
    train_labels = a.study / "intake_local/full_labels/train"
    expected_headers = {}
    found_in_scene = {scene:set() for scene in requests}
    locations = {}
    total = 0
    for f in train_labels.glob("DB_OPENSAR_VD_*.xml"):
        total += 1
        product, clean = header(f)
        if product in requests:
            key = f.stem.split("_")[-1]
            expected_headers[key] = clean
            found_in_scene[product].add(key)
            locations[key] = requests[product][1] / "native"
    if total != 2671 or any(found_in_scene[s] != ids for s,(ids,_) in requests.items()):
        raise ValueError("Manifest does not agree with every chip in the selected official training acquisition")
    for _, dest in requests.values():
        (dest / "native").mkdir(parents=True, exist_ok=True)
    snapshot = Snapshot(a.study / "intake_local/range_cache/train/range_compressed_rescaled")
    if snapshot.limit != snapshot.total:
        raise ValueError("Official training cache incomplete")
    shapes = {}
    seen = set()
    with zstandard.ZstdDecompressor().stream_reader(snapshot, closefd=False) as decomp:
        with tarfile.open(fileobj=decomp, mode="r|", bufsize=2**20) as archive:
            for member in archive:
                fname = Path(member.name).name
                match = re.fullmatch(r"s1[a-z]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy", fname)
                if not match or not member.isfile():
                    continue
                key = match[1]
                if key in seen:
                    raise ValueError("Repeated official training VH chart")
                seen.add(key)
                if key not in all_ids:
                    continue
                if not 0 < member.size < 16_000_000:
                    raise ValueError("Unexpected array size")
                raw = archive.extractfile(member).read()
                arr = np.load(io.BytesIO(raw), allow_pickle=False)
                if arr.ndim != 2 or arr.shape[1] != 512 or not np.iscomplexobj(arr) or not np.isfinite(arr).all():
                    raise ValueError("Invalid native VH array")
                shapes[key] = list(arr.shape)
                write_atomic(locations[key]/fname, raw)
                write_atomic(locations[key]/("DB_OPENSAR_VD_"+key+".xml"), expected_headers[key].encode("utf8"))
    if len(seen) != 2671 or set(shapes) != all_ids:
        raise ValueError("Incomplete official source extraction")
    cached = read(a.study / "chart_detection/charts_private/train/index_private.json")
    independently_recorded = {str(r["patch"]):r["native_shape"] for r in cached if str(r["patch"]) in all_ids}
    if shapes != independently_recorded:
        raise ValueError("Disagrees with the previous independent NPY-header extraction")
    for ids, dest in requests.values():
        batch = {k:shapes[k] for k in sorted(ids, key=int)}
        (dest / "native_shapes.json").write_text(json.dumps(batch), encoding="utf8")
    print("Acquisition-only VH fixtures", len(shapes), flush=True)


def export_power(a):
    from frames import analyze
    _, ids = selected(a.selection)
    dest = a.out / "packs"
    dest.mkdir(parents=True, exist_ok=True)
    names = {}
    for path in (a.out / "native").glob("*-vh-*-VD_*_rescaled.npy"):
        names[re.search(r"VD_(\d+)_rescaled",path.name)[1]] = path
    if set(names) != ids:
        raise ValueError("Missing raw arrays")
    for key, path in names.items():
        raw = np.load(path, allow_pickle=False)
        spec, centers = analyze(raw)
        power = np.square(np.abs(spec)).astype(np.float32)
        clean = (path.parent / ("DB_OPENSAR_VD_"+key+".xml")).read_text(encoding="utf8")
        np.savez(dest/(key+".npz"), power=power, centers=centers, sample_count=len(raw), header=clean)
    print("Pure VH power", len(names), flush=True)


def project_all(a):
    import torch
    from project_power import project
    scene, ids = selected(a.selection)
    cfg = read(a.study / "early_disjoint/calibrate/result.json")["selected"]
    safe = a.study / "engineering_local/safe_annotations"
    paths = sorted((a.out / "packs").glob("*.npz"))
    if {p.stem for p in paths} != ids:
        raise ValueError("Unexpected real-power cohort")
    checked = set()
    images = a.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for p in paths:
        with np.load(p, allow_pickle=False) as bundle:
            if set(bundle.files) != {"power","centers","sample_count","header"}:
                raise ValueError("Only the real-power interface is allowed")
            power, centers = bundle["power"], bundle["centers"]
            samples = int(bundle["sample_count"].item())
            clean = ET.fromstring(str(bundle["header"].item()))
        swath = clean.findtext("SARData/SLCSwath")
        if clean.findtext("SARData/SARProduct") != scene:
            raise ValueError("Wrong acquisition inside power fixture")
        if swath not in checked:
            if ET.parse(safe / scene / ("IW"+swath+".xml")).findtext(".//adsHeader/polarisation") != "VH":
                raise ValueError("SAFE and image polarization do not agree")
            checked.add(swath)
        img = project(power, centers, samples, clean, safe, cfg["sign"], cfg["migrate"], cfg["bandwidth"])
        np.save(images/(p.stem+".npy"),img,allow_pickle=False)
    print("Frozen power maps",len(paths), "swaths",len(checked),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("extract","export-power","project"))
    for field in ("study","selection","out"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--extra-selection-out", type=Path, nargs=2, action="append",
                   help="Additional manifest and destination sharing this training archive read (extract stage)")
    args=p.parse_args()
    {"extract":extract, "export-power":export_power, "project":project_all}[args.stage](args)

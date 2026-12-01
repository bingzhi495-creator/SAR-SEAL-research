"""Anonymous source-level checks; no training, object coordinates or identity tables."""
import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import sys
from urllib.parse import urlencode

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image

PIN = "9a9600e7dfbaa24ff5a72c81061fbbbfed865847"
REPO = "BloodAxe/xView3-The-First-Place-Solution"
RAW = f"https://raw.githubusercontent.com/{REPO}/{PIN}/"
DAYS = {"20200719", "20200724", "20200824", "20200910", "20200126", "20200214", "20200928"}


def get(s, url):
    r = s.get(url, timeout=30)
    r.raise_for_status()
    return r


def release(s, study):
    rec = get(s, f"https://api.github.com/repos/{REPO}/releases/tags/1.0").json()
    weights = [a for a in rec["assets"] if a["name"].endswith(".pth")]
    ensemble, = [a for a in rec["assets"] if a["name"].endswith(".jit")]
    first = min(weights, key=lambda a: (a["size"], a["name"]))
    with s.get(first["browser_download_url"], headers={"Range": "bytes=0-31", "Accept-Encoding": "identity"},
               stream=True, timeout=30) as r:
        assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes 0-31/{first['size']}"
        h = r.raw.read(32)
    assert len(h) == 32 and h.startswith(b"PK\x03\x04")
    code = {p: get(s, RAW + p).text for p in [
        "scripts/v2s_unet_s2_full.sh", "scripts/b4_unet_s2.sh", "configs/dataset/leaky_valid_4fold.yaml",
        "xview3/centernet/models/heads/decoupled_head.py", "xview3/dataset/data_module.py", "xview3/dataset/splitters/validation.py"]}
    assert "CENTERNET_OUTPUT_VESSEL_MAP: predicted_classes[:, 0:1]" in code["xview3/centernet/models/heads/decoupled_head.py"]
    assert "  - vh\n  - vv" in code["configs/dataset/leaky_valid_4fold.yaml"] and "splitter: valid_only" in code["configs/dataset/leaky_valid_4fold.yaml"]
    assert "ValidationOnlySplitter" in code["xview3/dataset/data_module.py"] and "valid_only" in code["xview3/dataset/data_module.py"]
    assert "leaky_valid_4fold" in code["scripts/v2s_unet_s2_full.sh"] and "for FOLD in 0 1 2 3" in code["scripts/v2s_unet_s2_full.sh"]
    assert "leaky_valid_4fold" in code["scripts/b4_unet_s2.sh"]
    assert all(k in code["xview3/dataset/splitters/validation.py"] for k in [
        '"validation.csv"', "StratifiedGroupKFold", "main_training_data.fold != fold", "groups=main_training_data.scene_id"])
    def table(key):
        return {r["scene_id"]: r for r in csv.DictReader(StringIO(get(s,RAW + f"configs/dataset/{key}.csv").text))}
    official, a, b = [table(p) for p in ["scene_split", "valid_4fold_split", "valid_only_split"]]
    scenes = json.loads((study / "teacher_split_audit/overlap.json").read_text(encoding="utf-8"))["scenes"]
    rows = {}
    for key, row in scenes.items():
        if row["utc_day"] not in DAYS:
            continue
        rows[row["utc_day"]] = dict(r34_fit=row["author_fit_roster"], winner_official_split=official[key]["official_split"],
            illustrative_csv_folds=[int(a[key]["fold"]), int(b[key]["fold"])])
    assert set(rows) == DAYS and len(set(r["winner_official_split"] for r in rows.values())) == 1
    return dict(commit=PIN, release="1.0", single_models=len(weights), individual_sizes=dict(Counter(str(w["size"]) for w in weights)),
        ensemble_size=ensemble["size"], checked_single_header=dict(bytes=32, http=206, zip_signature=True),
        v2s_fold_schedule=[0, 1, 2, 3], b4_script_lists=[0, 2, 3],
        published_official_partition_counts=dict(Counter(x["official_split"] for x in official.values())),
        scene_metadata_only=dict(sorted(rows.items())))


def fusar(s, Archive):
    page = BeautifulSoup(get(s, "https://emwlab.fudan.edu.cn/resources/list.htm").content, "html.parser")
    file_id = "1SOEMud9oUq69gxbfcBkOvtUkZ3LWEpZJ"
    assert any(file_id in a["href"] for a in page.select("a[href]"))
    u = "https://drive.usercontent.google.com/download"
    with s.get(u, params={"id": file_id, "export": "download"}, stream=True, timeout=25) as init:
        init.raise_for_status()
        if "html" in init.headers.get("Content-Type", ""):
            form = BeautifulSoup(init.content, "html.parser").select_one("form#download-form")
            assert form and form["action"] == u
            target = form["action"] + "?" + urlencode({f["name"]: f.get("value", "") for f in form.select("input[name]")})
        else:
            target = init.url
    with s.get(target, headers={"Range": "bytes=0-31"}, stream=True, timeout=20) as r:
        assert r.status_code == 206
        size = int(r.headers["Content-Range"].split("/")[-1])
        assert r.raw.read(4) == b"PK\x03\x04"
    archive = Archive(s, target, size)
    tiffs = [PurePosixPath(k) for k in archive.members if k.lower().endswith((".tif", ".tiff"))]
    routes = {str(p.parent) for p in tiffs}
    negative = ["marinecategory", "likeship", "strongfalsealarm", "strongscatter", "windmill", "searanch", "buoy", "clutter"]
    cargo = sorted(str(p) for p in tiffs if "cargo" in [z.lower() for z in p.parts])
    assert len(cargo) >= 2
    tested = []
    for p in cargo[:2]:
        b = archive.member(p)
        with Image.open(BytesIO(b)) as im:
            arr = np.asarray(im)
            assert arr.shape[:2] == (512, 512) and np.ptp(arr) > 0
            tested.append(dict(shape=list(arr.shape), dtype=str(arr.dtype)))
    return dict(official_page="https://emwlab.fudan.edu.cn/resources/list.htm", archive_size=size, members=len(archive.members),
        tiffs=len(tiffs), tiff_parent_dirs=len(routes), tiff_names_with_ship_prefix=sum(p.name.lower().startswith("ship_") for p in tiffs),
        archive_nonship_category_keywords_present={k: any(k in d.lower() for d in routes) for k in negative},
        cargo_tiffs_crc_checked=tested, archive_range_bytes=archive.bytes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--archive-module", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.archive_module))
    from archive import Archive, Public
    with Public() as sess:
        result = dict(winner=release(sess, a.study), fusar=fusar(sess, Archive))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

"""Check author-labelled, single-pass S1 EW icebergs from Mendeley Data version 3."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import requests
from scipy.ndimage import label

API = "https://data.mendeley.com/public-api/datasets/2k7m8fwp3p/"
PATTERN = re.compile(r"^(S1[AB]_EW_GRDM_1SDH_(\d{8})T\d{6}_\d{8}T\d{6}_[0-9A-F]{6}_[0-9A-F]{6}_[0-9A-F]{4})_")


def get_files(session, folder):
    r = session.get(API + "files", params={"folder_id": folder, "version": 3, "$start": 0, "$limit": 1000}, timeout=25)
    r.raise_for_status()
    files = r.json()
    assert len(files) < 1000
    return {f["filename"]: f["content_details"] for f in files}


def payload(session, item, cache):
    assert item["size"] <= 1200000
    expected = item["sha256_hash"]
    local = cache / (expected + ".tif")
    if local.exists():
        body = local.read_bytes()
    else:
        r = session.get(item["download_url"], timeout=30)
        r.raise_for_status()
        body = r.content
    assert len(body) == item["size"] and hashlib.sha256(body).hexdigest() == expected
    if not local.exists():
        local.write_bytes(body)
    return body


def main(geo_lib, cache):
    sys.path.insert(0, str(geo_lib))
    from rasterio.io import MemoryFile
    s = requests.Session()
    s.auth = lambda req: req
    folders = s.get(API + "folders/3", timeout=25).json()
    parent, = [f["id"] for f in folders if f["name"] == "S1UnetPlusPlus"]
    ids = {f["name"]: f["id"] for f in folders if f.get("parent_id") == parent}
    images = get_files(s, ids["imgs"])
    masks = get_files(s, ids["masks"])
    pairs = sorted(k for k in images if PATTERN.match(k) and k[:-4] + "_mask.tif" in masks)
    unique = {PATTERN.match(k)[1] for k in pairs}
    sampled, seen = [], set()
    # Earliest four distinct source acquisitions, one lexical pair each, before 2020.
    for name in sorted(pairs, key=lambda n: (PATTERN.match(n)[2], n)):
        m = PATTERN.match(name)
        if m[1] in seen or m[2] >= "20200101":
            continue
        seen.add(m[1])
        im = payload(s, images[name], cache)
        ma = payload(s, masks[name[:-4] + "_mask.tif"], cache)
        with MemoryFile(im) as ib, MemoryFile(ma) as mb, ib.open() as ras, mb.open() as ref:
            assert ras.shape == ref.shape and ref.count == 1
            arr, truth = ras.read(), ref.read(1)
            vals, n = np.unique(truth, return_counts=True)
            assert set(vals) <= {0, 1, 255} and len(vals) == 2 and 0 in vals
            fg = truth != 0
            valid = np.isfinite(arr).all(axis=0)
            assert valid.any() and all(np.ptp(a[valid]) > 0 for a in arr)
            _, components = label(fg, structure=np.ones((3, 3), dtype=bool))
            sampled.append(dict(year=int(m[2][:4]), size=list(truth.shape), bands=ras.count,
                                image_dtype=str(arr.dtype), mask_code_counts={str(int(k)): int(v) for k, v in zip(vals, n)},
                                connected_regions_8=int(components), finite_all_band_pixels=int(valid.sum()),
                                positive_pixels_with_all_bands=int((valid & fg).sum()),
                                median_by_band_within_author_mask=[float(np.median(a[valid & fg])) for a in arr],
                                median_by_band_other_valid=[float(np.median(a[valid & ~fg])) for a in arr],
                                image_has_crs=bool(ras.crs), mask_has_crs=bool(ref.crs),
                                same_grid=bool(ras.transform == ref.transform and ras.crs == ref.crs),
                                cell_size=[abs(ras.transform.a), abs(ras.transform.e)], file_bytes=len(im) + len(ma)))
        if len(sampled) == 4:
            break
    assert len(sampled) == 4
    return dict(doi="10.17632/2k7m8fwp3p.3", license="CC BY 4.0", files=dict(
        image_records=len(images), mask_records=len(masks), ew_named_images=sum(bool(PATTERN.match(k)) for k in images),
        ew_named_masks=sum(bool(PATTERN.match(k)) for k in masks), exact_paired_tiffs=len(pairs),
        paired_unique_ew_grd_names=len(unique), paired_by_year=dict(sorted(Counter(PATTERN.match(k)[2][:4] for k in pairs).items()))),
        rule="first four distinct pre-2020 acquisitions by date, first matching TIFF name per acquisition",
        checked=sampled)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geodeps", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(main(a.geodeps, a.cache), indent=2, allow_nan=False) + "\n", encoding="utf-8")

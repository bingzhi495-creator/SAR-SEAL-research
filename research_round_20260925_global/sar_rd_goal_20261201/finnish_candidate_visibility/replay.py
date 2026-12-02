"""Reconstruct two committed RD rankings and three fixed physical controls before association."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT", "D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
PROJECT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", "E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
WORK = DATA / HERE.name
FULL = HERE.parent / "finnish_full_water"
CACHE = DATA / FULL.name / "private"
OLD = ("classical_rd", "sea_background_rd")
ARMS = (*OLD, "within_z", "level_z", "ring_cnn")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiles(group):
    manifest = read(FULL / f"grid_{group}.json")
    for n, item in enumerate(sorted(manifest["parts"], key=lambda row: row["suffix"])):
        yield n, CACHE / str(group) / f"sea_{item['suffix']}.npz", item["search_core"]


def ensemble(prior, models, x):
    return np.mean([prior.scores(model, x) for model in models], axis=0)


def score_tile(path, cells, group, part, prior, models, stats):
    from search import ring_sum, score_grid
    with np.load(path) as src:
        power, focus, mask, core = (src[k] for k in ("power", "reference", "mask", "core"))
        xy = np.full((*mask.shape, 2), np.nan)
        xy[mask] = src["xy"]
    valid = mask & np.isfinite(power) & (power > 0) & np.isfinite(focus) & (focus > 0)
    count = ring_sum(valid.astype(np.int32))
    assert np.array_equal(core, ndimage.binary_erosion(valid, structure=np.ones((3,3))) & (count >= 100))
    assert core.sum() == cells
    maps = {arm: np.full(core.shape, -np.inf) for arm in ARMS}
    maps["classical_rd"] = score_grid(power, valid, core, count)
    if cells:
        # Match score_grid's original dB precision and subtraction order.
        db = 10 * np.log10(power[valid])
        anchor = np.median(db)
        centered = np.zeros(core.shape)
        centered[valid] = db - anchor
        ringmean = ring_sum(centered) / np.maximum(count, 1)
        sigma = np.sqrt(np.maximum(0, ring_sum(centered**2)/np.maximum(count,1) - ringmean**2))
        rr, cc = np.nonzero(core)
        assert (sigma[rr,cc] > 1e-6).all()
        windows = np.lib.stride_tricks.sliding_window_view(power, (3,3))
        for start in range(0, len(rr), 16384):
            r, c = rr[start:start+16384], cc[start:start+16384]
            p = windows[r-1,c-1]
            db_patch = 10 * np.log10(p.astype(float))
            m = np.median(10 * np.log10(p), axis=(1,2))
            # The native arrays may use float32. Apply the same dtype and
            # per-tile centering as score_grid for a numerically exact split.
            med = m - anchor
            maps["within_z"][r,c] = (centered[r,c]-med)/sigma[r,c]
            maps["level_z"][r,c] = (med-ringmean[r,c])/sigma[r,c]
            local = prior.relative(p)
            maps["sea_background_rd"][r,c] = ensemble(prior, models, local)
            ringdb = (ringmean[r,c] + anchor)[:,None,None]
            alternate = (np.clip(db_patch-ringdb,-12,12)/12).astype("f4")
            maps["ring_cnn"][r,c] = ensemble(prior, models, alternate)
            # Same batch size for both to remove any CPU kernel-order differences.
            uniform = prior.relative(p.astype(float)*10**.6)
            stats["max_6db_input_change"] = max(stats["max_6db_input_change"], float(np.max(np.abs(local-uniform))))
            stats["max_6db_score_change"] = max(stats["max_6db_score_change"], float(np.max(np.abs(maps["sea_background_rd"][r,c]-ensemble(prior,models,uniform)))))
            stats["cells_6db"] += len(r)
        error = np.abs(maps["classical_rd"][core] - maps["within_z"][core] - maps["level_z"][core])
        stats["max_z_split_error"] = max(stats["max_z_split_error"], float(error.max()))
        maps["sigma_db"] = sigma
    np.savez_compressed(WORK / f"map_{group}_{part}.npz", **maps)
    peaks = {}
    for arm in ARMS:
        score = maps[arm]
        local = core & (score == ndimage.maximum_filter(score, size=3, mode="constant", cval=-np.inf))
        if arm in ("classical_rd","within_z","level_z"):
            local &= score > 0
        peaks[arm] = [(arm, float(score[r,c]), group, part, int(r), int(c), *xy[r,c])
                      for r,c in zip(*np.nonzero(local))]
    return peaks


def pack(rows):
    # score, group, part, row, column, easting, northing. Kept only in local work cache.
    return np.array([row[1:] for row in rows], dtype=float).reshape(-1,7)


def main():
    sys.path.insert(0, str(HERE.parent / "finnish_independent_sea"))
    from blind import frozen_models
    prior, nets, _ = frozen_models(PROJECT,DATA)
    from search import suppress
    lock = read(FULL/"blind.json")
    stats = dict(max_z_split_error=0., cells_6db=0, max_6db_input_change=0., max_6db_score_change=0.)
    parts = {}
    WORK.mkdir(exist_ok=True)
    for group in lock["cohorts"]["with_partial"]["groups"]:
        parts[group] = [score_tile(path,n,group,pi,prior,nets["sea_background"],stats)
                        for pi,path,n in tiles(group)]
    assert stats["max_z_split_error"] < 1e-10 and stats["max_6db_input_change"] < 1e-5
    report = {}
    for scope, row in lock["cohorts"].items():
        orig = CACHE / f"blind_{scope}.npz"
        assert sha(orig) == row["blind_sha256"]
        saved, counts = {}, {}
        with np.load(orig) as committed:
            for arm in ARMS:
                peaks = [p for g in row["groups"] for tile in parts[g] for p in tile[arm]]
                kept = pack(suppress(peaks))
                before = pack(sorted(peaks, key=lambda p: (-p[1], *p[2:6])))
                saved[arm+"__before"], saved[arm+"__after"] = before, kept
                counts[arm] = dict(before=len(before), after=len(kept))
                if arm in OLD:
                    trace = row["reports"][arm]
                    assert len(before) == trace["local_peaks"] and len(kept) == trace["after_nms"]
                    for key in trace["detected"]:
                        if key in ("low", "medium"):
                            subset = kept[:row["caps"][("low","medium").index(key)]]
                        else:
                            subset = kept[kept[:,0] >= trace["thresholds"][key]]
                        assert np.array_equal(subset[:,[1,0,5,6]], committed[arm+"__"+key]), (scope,arm,key)
        path = WORK/f"peaks_{scope}.npz"
        np.savez_compressed(path, **saved)
        report[scope] = dict(area_km2=row["area_km2"], core_cells=row["total_core_cells"],
                budgets=sorted([*row["caps"],row["reports"]["sea_background_rd"]["detected"]["source"]]),
                counts=counts, original_outputs_exact=True, local_commitment=sha(path))
    write(HERE/"blind_diagnostic.json", dict(association_read=False, scopes=report, numerical_checks=stats))


if __name__ == "__main__":
    main()

"""Replay one earlier RD candidate bank on the registered September development sea."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "older_rd_candidate_replay"))
import replay as prior

AUGUST = "20200824"
SEPTEMBER = "20200910"


def read_calls(data, day, scope):
    with np.load(data / prior.HERE.name / f"{day}_{scope}.npz", allow_pickle=False) as values:
        return values["ordinary"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_mask_points(mask, rows, cols):
    valid = (rows >= 0) & (rows < mask.shape[0]) & (cols >= 0) & (cols < mask.shape[1])
    result = np.zeros(len(rows), bool)
    result[valid] = mask[rows[valid], cols[valid]]
    return result


def areas(prior_domain, current_domain, prior_aff, curr_aff):
    """Integer-translated equal-area 20 m UTM cells on both measurement grids."""
    rows = max(r + t.shape[0] for (r, c), t in prior_domain.items())
    cols = max(c + t.shape[1] for (r, c), t in prior_domain.items())
    old = np.zeros((rows, cols), bool)
    for (r, c), tile in prior_domain.items():
        old[r:r + tile.shape[0], c:c + tile.shape[1]] = tile
    assert prior_aff.a == curr_aff.a == -prior_aff.e == -curr_aff.e == 20
    dc, dr = (~prior_aff) * (curr_aff.c, curr_aff.f)
    assert (dc, dr) == (round(dc), round(dr))
    count = Counter()
    for (r, c), tile in current_domain.items():
        rr, cc = np.nonzero(tile)
        rr, cc = rr + r + int(dr), cc + c + int(dc)
        center = get_mask_points(old, rr, cc)
        both = center & get_mask_points(old, rr, cc - 30) & get_mask_points(old, rr, cc + 30)
        count.update({"total": len(rr), "historical_center": int(center.sum()), "all_three": int(both.sum())})
    return {k: {"cells": n, "km2": n * .0004} for k, n in count.items()}


def run(data):
    output = data / HERE.name
    output.mkdir(exist_ok=True)
    old = read_calls(data, AUGUST, "full")
    src_aff, src_inv = prior.grid(AUGUST)
    physical_tree = cKDTree(np.stack([station[1] for station in prior.xyz(old, src_inv, src_aff)]))
    old_domain = prior.masks(data, AUGUST, "full")
    old_bank = (old, physical_tree, old_domain, src_aff, src_inv)
    new_geo = prior.grid(SEPTEMBER)
    assert new_geo[1].source_crs == src_inv.source_crs
    locks_file = PUBLIC / "dense_polar_channels" / "thresholds.json"
    locks = prior.get(locks_file)["locks"]["aligned"]
    assert locks["cal_recall80"] == -2.3752784729003906 and locks["cal_strict"] == -.6399296522140503
    result = dict(source_date=AUGUST, target_date=SEPTEMBER, source_candidate_count=len(old),
                  source_high_count=int(np.count_nonzero(old[:, 0] >= locks["cal_recall80"])),
                  source_area_km2=sum(np.count_nonzero(m) for m in old_domain.values()) * .0004,
                  july_thresholds_sha256=digest(locks_file), thresholds=locks, areas={}, coverage={}, scopes={})
    for scope in ("full", "sub"):
        original = read_calls(data, SEPTEMBER, scope)
        models, info, support = prior.make_scores(original, new_geo, old_bank, locks["cal_recall80"])
        np.savez_compressed(output / f"{scope}.npz", **models)
        info["current_high_total"] = int((original[:, 0] >= locks["cal_recall80"]).sum())
        info["current_high_at_triple_supported"] = int((support & (original[:, 0] >= locks["cal_recall80"])).sum())
        result["coverage"][scope] = info
        result["areas"][scope] = areas(old_domain, prior.masks(data, SEPTEMBER, scope), src_aff, new_geo[0])
    # Scores for both scopes have been saved before requesting this date's reference.
    refs_by_scope, affine, inverse = prior.core.reference_sets(SEPTEMBER, data)
    for scope, key in (("full", "full_supported"), ("sub", "external_supported")):
        refs, registered_area = refs_by_scope[key]
        roles = Counter(kind for kind, _ in refs)
        assert abs(result["areas"][scope]["total"]["km2"] - registered_area) < 1e-8
        pack = dict(area_km2=registered_area, ships=roles["ship"], reference_roles=roles,
                    allowed_extra=int(registered_area // 1000), methods={})
        result["scopes"][scope] = pack
        with np.load(output / f"{scope}.npz", allow_pickle=False) as models:
            for method in models.files:
                marked = prior.core.mark(models[method], refs, affine, inverse)
                stats = prior.core.summaries(marked, roles["ship"], registered_area, locks)
                if method == "ordinary":
                    source = prior.get(PUBLIC / "dense_identity_heads" / f"scores_{SEPTEMBER}.json")
                    assert stats == source["models"]["ordinary"][key]
                pack["methods"][method] = stats
    assert result["scopes"]["full"]["ships"] == 123
    assert result["july_thresholds_sha256"] == digest(locks_file)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)


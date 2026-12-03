"""Test co-located actual and phase-scrambled spectral readings on fixed proposals."""
import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
NATIVE = PUBLIC / "west_native_spectral_proposals"
CASCADE = PUBLIC / "west_spectral_proposal_cascade/cascade.py"
STRICT = PUBLIC / "west_preserved_score_distribution/lock.json"
ARMS = ("real", "phase_only", "paired_difference", "wrong_site_difference")
GROUP_SIZE = 8


def retain_peak_values(observed, rows, power, phase):
    """Keep the generating chart of the winning real peak, including its controls."""
    for (score, row, col), p, s in zip(rows, power, phase, strict=True):
        key = int(row), int(col)
        previous = observed.get(key)
        if previous is None or score > previous[0]:
            observed[key] = float(score), float(p), float(s)


def wrong_site_phase(power, phase):
    if len(power) < 2:
        return phase.copy()
    order = np.argsort(power, kind="stable")
    changed = phase.copy()
    groups = np.array_split(order, (len(power) + GROUP_SIZE - 1) // GROUP_SIZE)
    for ids in groups:
        changed[ids] = phase[np.roll(ids, len(ids)//2)]
    return changed


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ordered_scores(observed, rows):
    details = np.asarray([observed[tuple(v[1:].astype(int))] for v in rows], dtype=float).reshape(-1, 3)
    real, power, phase = details.T
    np.testing.assert_array_equal(rows[:, 0], real)
    assert np.isfinite(details).all()
    swapped = wrong_site_phase(power, phase)
    contrast = {"real": real, "phase_only": phase, "paired_difference": real - phase,
                "wrong_site_difference": real - swapped}
    out = {}
    for arm, signal in contrast.items():
        order = np.lexsort((rows[:, 2], rows[:, 1], -real, -signal))
        percentile = rankdata(signal) / (len(rows) + 1)
        out[arm] = np.column_stack((percentile[order], rows[order, 1:]))
    stats = {"measured": len(rows), "changed_phase_values": int(np.sum(swapped != phase)),
             "real_minus_phase_median": float(np.median(real - phase)) if len(rows) else None}
    return out, stats


def frame(r, native, project, data, day):
    remembered = {}
    pack = native.prepare(r, project, data, day, record_real_peaks=partial(retain_peak_values, remembered))
    arms = {a: {} for a in ARMS}
    receipt = {}
    for band in native.BANDS:
        rows = pack[2]["real_concentration", band]
        got, context = ordered_scores(remembered, rows)
        for arm in ARMS:
            arms[arm][band] = got[arm]
        receipt[band] = context
    return pack, arms, receipt


def run(project, data, dest):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / n) for n in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    native = SimpleNamespace(**runpy.run_path(str(NATIVE / "search.py")))
    cascade = SimpleNamespace(**runpy.run_path(str(CASCADE)))
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    inherited = json.loads((NATIVE / "lock.json").read_bytes())
    original_strict = json.loads(STRICT.read_bytes())["arms"]["original"]["trials"][0]["strict"]
    early, arms, captured = frame(r, native, project, data, native.DAYS[0])
    assert early[-1] == inherited["early_support"]
    registered = native.cutoffs(early[2])
    assert {f"{m}_{b}": v for (m,b), v in registered.items()} == inherited["candidate_admission"]
    frozen = cascade.before_late(r, native, project, data, early, arms, original_strict)
    locked = dest / "lock.json"
    r.engine.save(locked, {**frozen, "phase_sources": captured, "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
                            "original_july_strict": original_strict, "prior_native_lock_sha256": digest(NATIVE / "lock.json")})
    print("July lock saved before later roles.", flush=True)
    output = {}
    for d in native.DAYS[1:]:
        pack, arms, context = frame(r, native, project, data, d)
        v = cascade.test_day(r, native, project, data, d, pack, arms, frozen, original_strict["threshold"], registered)
        output[d] = {**v, "phase_sources": context}
    def aggregate(records):
        return {key: int(sum(item[key] for item in records)) for key in cascade.FIELDS}

    pooled = {}
    for a in ARMS:
        scoped = [record["methods"][a] for record in output.values()]
        pooled[a] = {}
        pooled[a]["frozen_append_to_original_strict"] = aggregate([v["frozen_append_to_original_strict"] for v in scoped])
        pooled[a]["same_count_append_to_original_high"] = {
            b: {str(n): aggregate([v["same_count_append_to_original_high"][b][str(n)] for v in scoped])
                for n in cascade.EQUAL_COUNTS} for b in native.BANDS}
    old = aggregate([x["prior_frozen_raw_append_to_high"] for x in output.values()])
    assert (old["total"], old["matches"], old["extra"], old["old_unreachable"]) == (43, 2, 41, 1)
    real = pooled["real"]["same_count_append_to_original_high"]["outer"]["12"]
    assert (real["total"], real["matches"], real["extra"], real["old_unreachable"]) == (24, 2, 22, 1)
    area, ships = r.engine.SCOPES["full"]
    r.engine.save(dest / "results.json", {"by_day": output, "pooled": pooled,
        "prior_raw_additions": old, "area_km2": area, "ship_references": ships,
        "lock_sha256": digest(locked), "formal_confirmation_scored": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="verify_paired_phase_peaks_") as t:
            out = Path(t)
            run(a.project, a.data, out)
            names = ("lock.json", "results.json")
            assert all((out/n).read_bytes() == (HERE/n).read_bytes() for n in names)
        (HERE / "verification.json").write_text(json.dumps({
            "byte_exact": {n:digest(HERE/n) for n in names}, "original_order_and_roles_exact": True,
            "formal_confirmation_scored": False}, indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE / "lock.json").exists()
        run(a.project, a.data, HERE)


if __name__ == "__main__":
    main()

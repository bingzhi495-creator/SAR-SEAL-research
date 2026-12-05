"""Replay a frozen, symmetric slant-band nuisance penalty on West candidate coordinates."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.special import logit


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
ARMS = ("original", "whole_chip_background", "symmetric_flanks", "moved_symmetric_flanks")
WIDTH = 4
MAX_DOWN = .5
FILES = ("lock.json", "results.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf-8", newline="\n")


def center_start(column):
    size = 16
    return np.floor((column+.5)/32 - WIDTH/2 + .5).astype(int).clip(0, size-WIDTH)


def chosen(bands, chip, center):
    return bands[chip, center] - .5*(bands[chip, center-WIDTH] + bands[chip, center+WIDTH])


def background_penalty(gap):
    return MAX_DOWN * np.tanh(np.maximum(-gap, 0.))


def design(prob4, prob16, chips, centers):
    assert np.all((centers >= 4) & (centers <= 8))
    bands = logit(prob4.mean(axis=2))
    whole = logit(prob16[:, 0].mean(axis=1))
    wrong = 4 + ((centers-4+2) % 5)
    assert np.all(wrong != centers)
    return dict(whole_chip_background=bands[chips, centers]-whole[chips],
                symmetric_flanks=chosen(bands, chips, centers),
                moved_symmetric_flanks=chosen(bands, chips, wrong))


def check():
    affine = np.vstack((np.arange(13), np.arange(13)[::-1])).astype(float)
    chip, center = np.arange(2), np.array([4, 8])
    np.testing.assert_allclose(chosen(affine, chip, center), 0.)
    field = affine.copy()
    field[0, 0] += 5.; field[0, 8] += 5.
    np.testing.assert_allclose(chosen(field, chip, center), [-5., 0.])
    np.testing.assert_allclose(chosen(field[:, ::-1], chip, 12-center), chosen(field, chip, center))
    assert background_penalty(np.array([-5., 0.]))[0] <= MAX_DOWN


def observations(r, data, day, scope):
    ordinary = r.engine.audit.ordinary
    band_root = data/"native_rd_candidate_band"
    columns_scope = "cal" if day in EARLY else scope
    archive = data/"native_rd_chart_rerank/derived"
    with np.load(ordinary(band_root/f"{day}_{columns_scope}_columns.npz"), allow_pickle=False) as f:
        source, col = f["source"], f["col"]
    with np.load(ordinary(archive/f"{day}_{columns_scope}_scores.npz"), allow_pickle=False) as f:
        calls = f["base"]
    with np.load(ordinary(archive/f"{day}_{columns_scope}_association.npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(f["selected"], source)
    np.testing.assert_array_equal(r.engine.original(data, day, scope), calls)
    assert np.array_equal(source >= 0, np.isfinite(col))
    at = np.full(len(calls), -1, dtype=int)
    at[source >= 0] = center_start(col[source >= 0])
    support = (source >= 0) & (at >= 4) & (at <= 8)
    with np.load(ordinary(band_root/f"{day}_bands.npz"), allow_pickle=False) as f:
        assert (f["valid"][source[source >= 0]]).all()
        assert f["width_4"].shape[1:] == (13, 3) and f["width_16"].shape[1:] == (1, 3)
        widths = design(f["width_4"], f["width_16"], source[support], at[support])
    base_high = calls[:, 0] >= r.CUT
    counts = dict(original_candidates=len(calls), has_valid_chart=int((source >= 0).sum()),
                  common_symmetric_bands=int(support.sum()), original_above_high=int(base_high.sum()),
                  common_above_original_high=int((support & base_high).sum()),
                  represented_charts_on_common_support=int(len(np.unique(source[support]))),
                  selected_center_counts={str(c): int((at[support] == c).sum()) for c in range(4, 9)})
    revisions = {"original": calls}
    for method, gap in widths.items():
        assert np.isfinite(gap).all()
        outcome = calls.copy()
        change = background_penalty(gap)
        assert np.all((change >= 0.) & (change <= MAX_DOWN))
        outcome[support, 0] -= change
        assert np.all(outcome[:, 0] <= calls[:, 0])
        np.testing.assert_array_equal(outcome[~support], calls[~support])
        np.testing.assert_array_equal(outcome[:, 1:], calls[:, 1:])
        revisions[method] = outcome
        counts[method] = dict(nonzero_edits=int((change > 0.).sum()),
                              below_original_high_after_scoring=int((base_high & (outcome[:, 0] < r.CUT)).sum()))
    return calls, source, support, revisions, counts


def within_chart(geo, old, source, support, scores, cut):
    recorded = geo.mark(old[old[:, 0] >= cut])
    tags = np.full(len(old), "", dtype="<U18")
    for scalar, role, _, index in recorded:
        assert scalar == old[index, 0]
        tags[index] = role
    picked = support & ((tags == "tp") | (tags == "explicit_nonship"))
    info = dict(paired_wins_half_ties={arm: 0. for arm in ARMS}, same_chart_pairs=0, same_chart_count=0)
    for chip in np.unique(source[picked]):
        hit = np.flatnonzero(picked & (source == chip) & (tags == "tp"))
        bad = np.flatnonzero(picked & (source == chip) & (tags == "explicit_nonship"))
        if not len(hit) or not len(bad):
            continue
        info["same_chart_count"] += 1
        info["same_chart_pairs"] += len(hit)*len(bad)
        for arm in ARMS:
            edits = scores[arm][:, 0]-old[:, 0]
            gap = edits[hit, None]-edits[bad][None]
            wins = (gap > 1e-12).sum() + .5*(abs(gap) <= 1e-12).sum()
            info["paired_wins_half_ties"][arm] += float(wins)
    return info


def run(project, data, output):
    check()
    sys.path[:0] = [str(project/name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    api = r.engine.earlier_score

    def dates(days):
        combined = {arm: {} for arm in ARMS}
        details, pairing = {}, {}
        for day in days:
            calls, source, support, edits, details[day] = observations(r, data, day, "full")
            graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), day in EARLY)
            for arm, changed in edits.items():
                combined[arm][day] = graph.mark(changed)
            pairing[day] = within_chart(graph, calls, source, support, edits, r.CUT)
            print(day, details[day]["common_symmetric_bands"], "/", len(calls), flush=True)
        merged = {arm: r.engine.rank_inputs(rows) for arm, rows in combined.items()}
        return merged, details, pairing

    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early, support, pairs = dates(EARLY)
    calibrated = {}
    cal_names = ("cal_recall80", "cal_strict", "area_precision90")
    for arm, ranking in early.items():
        choices = api.summarize(ranking, n, area)
        calibrated[arm] = {key: api.snapshot(ranking, choices[key], n, area) for key in cal_names}
    lock = output/"lock.json"
    assert calibrated["original"]["cal_recall80"]["threshold"] == r.CUT
    strict = calibrated["original"]["cal_strict"]["threshold"]
    write(lock, dict(
        july_references=n, july_area_km2=area, july_diagnostics=pairs, coverage=support,
        fixed_original_high_threshold=r.CUT, fixed_original_strict_threshold=strict,
        subjects=calibrated, exact_same_physical_chip_and_iw=True, range_band_width=WIDTH,
        max_score_reduction=MAX_DOWN, model_fitted=False,
        protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
        late_references_used_before_lock=False, formal_confirmation_scored=False))
    print("July-only thresholds frozen before late references.", flush=True)
    late, test_support, paired = dates(LATE)
    area, n = r.engine.SCOPES["full"]
    assert sum(row["original_candidates"] for row in test_support.values()) == 30606
    outcomes = {}
    for arm, ranking in late.items():
        cuts = api.summarize(ranking, n, area)
        avg, same132 = cfar.prefix_metrics(ranking, ceil(.8*n))
        options = {key: api.snapshot(ranking, record["threshold"], n, area) if record else None
                   for key, record in calibrated[arm].items()}
        outcomes[arm] = dict(
            original_high=api.snapshot(ranking, r.CUT, n, area),
            original_strict=api.snapshot(ranking, strict, n, area), july_locked=options,
            retrospective_same132=api.snapshot(ranking, same132, n, area),
            retrospective_area=api.snapshot(ranking, cuts["area"], n, area),
            retrospective_area_precision90=api.snapshot(ranking, cuts["area_precision90"], n, area),
            candidate_pool_ap=avg)
    base = outcomes["original"]
    assert (base["original_high"]["tp"], base["original_high"]["fp"],
            base["original_strict"]["tp"], base["original_strict"]["fp"],
            base["retrospective_same132"]["fp"]) == (136, 631, 5, 4, 370)
    selected = outcomes["symmetric_flanks"]["retrospective_same132"]["fp"]
    other = [outcomes[arm]["retrospective_same132"]["fp"]
             for arm in ARMS if arm != "symmetric_flanks"]
    write(output/"results.json", dict(
        full_domain_area_km2=area, reference_ships=n, coverage=test_support, report=outcomes,
        same_chart_identity_pair_diagnostics=paired,
        primary_same132_improves_all_controls=all(selected < val for val in other),
        lock_sha256=digest(lock), formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and any((HERE/f).exists() for f in FILES):
        raise FileExistsError("Preserve the original symmetric-band diagnostic.")
    with TemporaryDirectory(prefix="symmetric_guards_", dir=HERE) as p:
        tmp = Path(p)
        run(args.project, args.data, tmp)
        if args.verify:
            receipt = {}
            for f in FILES:
                if (tmp/f).read_bytes() != (HERE/f).read_bytes():
                    raise ValueError(f"Independent replay disagrees in {f}")
                receipt[f] = digest(HERE/f)
            write(HERE/"verification.json", dict(byte_exact=receipt, formal_confirmation_scored=False))
        else:
            for f in FILES:
                (tmp/f).replace(HERE/f)

"""Compare empirical two-polarization background tails at equal alarm counts."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / 'west_stationary_center_coherence'
PROVENANCE = PUBLIC / 'rd_input_provenance' / 'RESULT_ZH.md'
FILES = ('lock.json', 'results.json')
ARMS = ('paired', 'independent', 'half_ring', 'quarter_ring')
WIDTHS = (.25, .5, 1.)
AMPLITUDES = (0., .125, .25, .5, 1.)
XY = np.mgrid[-16:17, -16:17].reshape(2, -1).T
RADIUS2 = (XY ** 2).sum(axis=1)
CENTER = (abs(XY) <= 1).all(axis=1)
PHASE = np.arctan2(XY[:, 0], XY[:, 1])
RINGS = tuple(np.flatnonzero((RADIUS2 >= a * a) & (RADIUS2 <= b * b) &
                             ((RADIUS2 > a * a) if a == 12 else True)) for a, b in ((8, 12), (12, 16)))
RINGS = tuple(r[np.argsort(PHASE[r], kind='stable')] for r in RINGS)


def arm_features(center, rings):
    cut = np.nanquantile(center, .75, axis=2, method='linear')
    tails = []
    for values, mask in rings:
        count = mask.sum(axis=1)
        hit0 = (values[:, 0] >= cut[:, :1]) & mask
        hit1 = (values[:, 1] >= cut[:, 1:]) & mask
        real = ((hit0 & hit1).sum(axis=1) + 1.) / (count + 1.)
        independent = ((hit0.sum(axis=1) + 1.) / (count + 1.)) * ((hit1.sum(axis=1) + 1.) / (count + 1.))
        control = []
        for ratio in (2, 4):
            hits = [np.count_nonzero(a[m] & np.roll(b[m], size // ratio))
                    for size, a, b, m in zip(count, hit0, hit1, mask, strict=True)]
            control.append((np.asarray(hits) + 1.) / (count + 1.))
        tails.append(-np.log(np.column_stack((real, independent, *control))))
    return (tails[0] + tails[1]) * .5


def extract(ordinary, data, day, calls, early):
    xy = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(xy, calls[:, 1:])
    groups = defaultdict(list)
    for i, coordinate in enumerate(xy):
        groups[tuple((coordinate // 512) * 512)].append(i)
    measured = np.full((len(calls), len(ARMS)), np.nan)
    statistics = dict(measured=0, masked_central=0, masked_inner=0, masked_outer=0,
                      exactly_all_cells=0, actual_tile_count=len(groups))
    root = data / 'dense_polar_channels' / day
    for (top, left), ids in groups.items():
        path = ordinary(root / f'{top}_{left}.npz')
        with np.load(path, allow_pickle=False) as tile:
            domain = tile['domain']
            powers = np.stack((tile['vh'], tile['vv']))
            origin = tile['offset']
            sr, sc, height, width = tile['core']
        np.testing.assert_array_equal(origin + [sr, sc], [top, left])
        for start in range(0, len(ids), 64):
            index = np.asarray(ids[start:start + 64])
            loc = xy[index, None, :] + XY
            pixel = loc - origin
            padded = np.clip(pixel, 0, np.asarray(domain.shape) - 1)
            rr, cc = padded.transpose(2, 0, 1)
            inside = (pixel == padded).all(axis=2)
            core = loc - (top, left)
            inside &= ((core >= [0, 0]) & (core < [height, width])).all(axis=2)
            if early:
                inside &= ((core >= 32) & (core < 480)).all(axis=2)
            observed = inside & domain[rr, cc]
            assert observed[:, RADIUS2 == 0].all()
            enough_center = observed[:, CENTER].sum(axis=1) >= 5
            enough_inner = observed[:, RINGS[0]].sum(axis=1) >= 32
            enough_outer = observed[:, RINGS[1]].sum(axis=1) >= 32
            valid = enough_center & enough_inner & enough_outer
            statistics['masked_central'] += int((~enough_center).sum())
            statistics['masked_inner'] += int((~enough_inner).sum())
            statistics['masked_outer'] += int((~enough_outer).sum())
            statistics['exactly_all_cells'] += int(observed.all(axis=1).sum())
            statistics['measured'] += int(valid.sum())
            if valid.any():
                z = powers[:, rr[valid], cc[valid]].transpose(1, 0, 2)
                mask = observed[valid]
                assert np.isfinite(z[mask[:, None, :].repeat(2, axis=1)]).all()
                center = np.where(mask[:, None, CENTER], z[..., CENTER], np.nan)
                rings = tuple((z[..., f], mask[:, f]) for f in RINGS)
                measured[index[valid]] = arm_features(center, rings)
    return measured, statistics


def exchange(scores, active, permitted, rank, cut, width, strength):
    base = np.where(active, scores, np.nan)
    allowed = permitted & np.isfinite(rank) & (abs(scores - cut) <= width) & (active | (scores < cut))
    use = np.flatnonzero(allowed)
    new = scores[use] + strength * rank[use]
    order = use[np.argsort(-new, kind='stable')]
    original = np.sort(scores[use])[::-1]
    base[use] = np.nan
    selected = original >= cut
    base[order[selected]] = original[selected]
    assert int((base >= cut).sum()) == int(active.sum())
    return base


def balanced_scores(values):
    scores = np.full_like(values, np.nan)
    available = np.isfinite(values).all(axis=1)
    m = int(available.sum())
    if m:
        scores[available] = (2 * rankdata(values[available], axis=0, method='average') - (m + 1)) / m
    return scores


def graph_bound(graph, mask):
    ships = {key: i for i, key in enumerate(sorted(graph.ship_ids))}
    edges = [(row, ships[ship]) for row in np.flatnonzero(mask) for ship in graph.neighbors[row][0]]
    rr, cc = zip(*edges) if edges else ([], [])
    matrix = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(mask), len(ships))).tocsr()
    return int(np.count_nonzero(maximum_bipartite_matching(matrix, perm_type='column') >= 0))


def prescore(base, rank, state, cut, n, area, arm, width, amplitude):
    all_marks, changes = {}, {}
    for day, (graph, calls, active, permit, axes, original) in state.items():
        prior = calls[:, 0]
        new = exchange(prior, active, permit, axes[:, ARMS.index(arm)], cut, width, amplitude)
        after = new >= cut
        offered = calls[after].copy()
        offered[:, 0] = new[after]
        marks = graph.mark(offered)
        before, now = base.identities(original), base.identities(marks)
        added = set(np.flatnonzero(after & ~active))
        removed = set(np.flatnonzero(active & ~after))
        assert len(added) == len(removed)
        changes[day] = dict(swapped=len(added), lost=len(before - now), gained=len(now - before),
                            removed_roles=dict(Counter(role for _, role, _, i in original if i in removed)),
                            added_roles=dict(Counter(role for _, role, _, i in marks if i in added)))
        all_marks[day] = marks
    chosen = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(all_marks), cut, n, area)
    return dict(point=chosen, identity=changes)


def run(project, data, out):
    base = SimpleNamespace(**runpy.run_path(str(BASE / 'study.py')))
    held = base.load('west_held_multitaper_line/study.py')
    affinity = base.load('west_split_spectrum_affinity/study.py')
    support = base.load('west_native_pulse_influence/study.py')
    stack = base.load('west_existing_gate_stack/study.py')

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase == 'calibration'
        lock = out / FILES[0]
        if not early:
            assert lock.is_file()
        inherited = base.AFFINITY / FILES[not early]
        cut = cuts['stacked']
        batches, _, peak = base.current_candidates(rank, frames, cut, project, data, base.read(inherited), held, affinity, support)
        reference = {d: base.identities(graph.mark(rows)) for d, (graph, rows, _) in batches.items()}
        assert held.snapshot(rank.engine, {d: graph.mark(rows) for d, (graph, _, rows) in batches.items()},
                             cut, n, area, reference) == peak
        state, measured = {}, {}
        for day, (g, _, high) in batches.items():
            graph, values, flags = frames[day]
            calls = values['stacked']
            assert g is graph and all(g.order[tuple(r[1:])] == i for i, r in enumerate(calls))
            original = graph.mark(high)
            active = np.zeros(len(calls), dtype=bool)
            active[[g.order[tuple(r[1:])] for r in high]] = True
            eligible = ~flags['either']
            x, receipt = extract(rank.engine.audit.ordinary, data, day, calls, early)
            available = np.isfinite(x).all(axis=1)
            axes = balanced_scores(x)
            state[day] = (g, calls, active, eligible, axes, original)
            local = {}
            for width in WIDTHS:
                up = (calls[:, 0] < cut) & (calls[:, 0] >= cut - width) & available & eligible
                down = (calls[:, 0] <= cut + width) & available & active
                local[str(width)] = dict(lower=int(up.sum()), upper=int(down.sum()),
                                         lower_with_ship_edge=sum(bool(g.neighbors[i][0]) for i in np.flatnonzero(up)))
                if not early:
                    local[str(width)]['room_if_retain_all_active'] = graph_bound(g, active | up)
            measured[day] = dict(**receipt, total_candidates=len(calls), full_active=int(active.sum()),
                                 active_common=int((active & available).sum()), windows=local)
        baseline = prescore(base, rank, state, cut, n, area, ARMS[0], WIDTHS[0], 0.)
        assert baseline['point'] == peak['point'] and all(x['swapped'] == 0 for x in baseline['identity'].values())
        options = {arm: {str(w): {str(a): prescore(base, rank, state, cut, n, area, arm, w, a)
                                  for a in AMPLITUDES} for w in WIDTHS} for arm in ARMS}
        result = dict(coverage=measured, arms=options, baseline=baseline, formal_confirmation_scored=False,
                      protocol_sha256=base.digest(HERE / 'PROTOCOL_ZH.md'), provenance_sha256=base.digest(PROVENANCE),
                      reference_sha256=base.digest(inherited))
        if early:
            chosen = {}
            old_nonship = peak['point']['breakdown']['explicit_nonship']
            old_fp = peak['point']['fp']
            for arm in ARMS:
                valid = []
                for w in WIDTHS:
                    for a in AMPLITUDES:
                        q = options[arm][str(w)][str(a)]
                        point = q['point']
                        nonship = point['breakdown'].get('explicit_nonship', 0)
                        # The same original number of emitted candidates usually makes an
                        # extra-count benefit equivalent to an additional confirmed/ignored row.
                        if nonship < old_nonship and point['fp'] < old_fp and not any(v['lost'] for v in q['identity'].values()):
                            valid.append((nonship, point['fp'], a, w))
                chosen[arm] = list(min(valid)[2:]) if valid else None
            result['late_read_before_lock'] = False
        else:
            chosen = base.read(lock)['selection']
            result['lock_sha256'] = base.digest(lock)
        actual = {arm: options[arm][str(entry[1])][str(entry[0])] if entry else baseline for arm, entry in chosen.items()}
        result.update(selection=chosen, frozen=actual)
        rank.engine.save(out / FILES[not early], result)
        print(phase, chosen, {k: (v['point']['tp'], v['point']['fp']) for k, v in actual.items()}, flush=True)

    with TemporaryDirectory(prefix='west_empirical_admission_stack_', dir=out) as tmp:
        stage = Path(tmp)
        stack.run(project, data, stage, observer=observer)
        for name in FILES:
            assert (stage / name).read_bytes() == (base.STACK / name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    assert all((HERE / f).exists() == args.verify for f in FILES)
    with TemporaryDirectory(prefix='west_empirical_admission_', dir=args.data) as tmp:
        upload = Path(tmp)
        run(args.project, args.data, upload)
        for name in FILES:
            if args.verify:
                assert (upload / name).read_bytes() == (HERE / name).read_bytes(), name
            else:
                (upload / name).replace(HERE / name)
    if args.verify:
        info = {'byte_exact': {f: sha256((HERE / f).read_bytes()).hexdigest() for f in FILES},
                'formal_confirmation_scored': False}
        (HERE / 'verification.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()

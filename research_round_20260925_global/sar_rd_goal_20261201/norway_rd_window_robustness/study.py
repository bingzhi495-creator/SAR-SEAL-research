"""Compare four fixed integrations of the original TOPS-guided Norway looks."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC / "norway_dpss_guided_window"
FILES = ("lock.json", "results.json")
RADII = (120, 200, 240)
ADDED = ("hann_without_largest", "hann_without_smallest", "hann_alternate", "dpss_two_without_largest")


def read_base():
    spec = spec_from_file_location("norway_guided_window_base", BASE / "study.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aggregate(powers, _order=None):
    a = powers["hann"]
    b = powers["dpss_two"]
    if a.shape != b.shape or a.shape[1] != 16:
        raise ValueError("Expected the 16 original frequency-guided windows")
    edges = np.partition(a, (4, 12), axis=1)
    upper = np.partition(b, 12, axis=1)
    return dict(zip(ADDED, (edges[:, :12].mean(axis=1), edges[:, 4:].mean(axis=1),
                           a[:, ::2].mean(axis=1), upper[:, :12].mean(axis=1)), strict=True))


def check_aggregation():
    windows = np.arange(1, 17, dtype=float)[None, :]
    tested = aggregate({"hann": windows, "dpss_two": 3 * windows})
    np.testing.assert_array_equal([tested[k][0] for k in ADDED], [6.5, 10.5, 8.0, 19.5])
    windows[:] = 5
    tested = aggregate({"hann": windows, "dpss_two": windows})
    np.testing.assert_array_equal([tested[k][0] for k in ADDED], [5.0] * len(ADDED))


def first_cover(rows, reference, associate):
    geometry = rows[:, [0, 2, 3]]
    full = len(associate(geometry, reference, 200)[0])
    ranks = []
    for target in range(1, len(reference) + 1):
        if target > full:
            ranks.append(None)
            continue
        left, right = 1, len(rows)
        while left < right:
            mid = (left + right) // 2
            if len(associate(geometry[:mid], reference, 200)[0]) >= target:
                right = mid
            else:
                left = mid + 1
        last_tie = np.searchsorted(-rows[:, 1], -rows[left - 1, 1], side="right")
        ranks.append(int(last_tie))
    return ranks


def assess(project, data, output, alarms, ordered, base):
    sys.path[:0] = [str(PUBLIC / "norway_focused_cnn"), str(PUBLIC / "north_atlantic_source_check")]
    from extended_reference import fetch
    from associate import associate

    locked = (output / "lock.json").read_bytes()
    assert not base.read(output / "lock.json")["reference_read_before_lock"]
    cache = data / "norway_focused_cnn/full_audited_water_reference/historical_vertices.json"
    assert cache.is_file() and not cache.is_symlink()
    reference, _, query = fetch(project, data)
    assert len(reference) == 4
    result = {k: dict(alarms=len(v), matched={
        str(r): len(associate(v[:, [0, 2, 3]], reference, r)[0]) for r in RADII}) for k, v in alarms.items()}
    prior = base.read(BASE / "results.json")["results"]
    for key, item in result.items():
        if key in prior:
            assert item == prior[key]
    base.save(output / "results.json", dict(reference_count=4, reference_summary=query, results=result,
              earliest_200m_prefix={k: first_cover(v, reference, associate) for k, v in ordered.items()},
              lock_sha256=sha256(locked).hexdigest(), formal_engineering_scored=False,
              full_vessel_truth_available=False))


def run(project, data, output, base):
    sys.path[:0] = [str(base.GATE), str(PUBLIC / "finnish_independent_sea")]
    from blind import apply_rules
    from search import suppress

    check_aggregation()
    tapers = dpss(128, 1.5, Kmax=2).astype(np.float32)
    original_gate = base.read(base.GATE / "lock.json")
    original = base.read(BASE / "lock.json")
    register = base.read(PUBLIC / "norway_rd_search" / "blind.json")
    peaks = defaultdict(list)
    groups = {g: base.evaluate(g, register, peaks, tapers, None, original_gate, window_aggregation=aggregate)
              for g in base.primary.GROUPS}
    assert groups == {int(g): record for g, record in original["groups"].items()}
    area = register["union_km2"]
    assert area == original["area_km2"]
    cuts = {f"classical_{arm}": {"z4": 4.0} for arm in (*base.ARMS, *ADDED)}
    counts, alarms = apply_rules(area, peaks, cuts)
    for arm in base.ARMS:
        key = f"classical_{arm}"
        assert counts[key] == original["scores"][key]
    ordered = {name: np.asarray([(p[2], p[1], *p[-2:]) for p in suppress(peaks[name])], dtype="<f8").reshape(-1, 4)
               for name in cuts}
    base.save(output / "lock.json", dict(area_km2=area, groups=groups, scores=counts,
              protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
              full_order_hashes={k: sha256(v.tobytes()).hexdigest() for k, v in ordered.items()},
              reference_read_before_lock=False, previous_counts_reproduced=True))
    print("Original scores reproduced and all integrations frozen before AIS.", flush=True)
    assess(project, data, output, alarms, ordered, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    base = read_base()
    base.primary.modules(args.project, args.data)
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Existing aggregation results require --verify.")
    with TemporaryDirectory(prefix="replay_", dir=HERE) as work:
        output = Path(work)
        run(args.project, args.data, output, base)
        if args.verify:
            hashes = {}
            for name in FILES:
                current = (HERE / name).read_bytes()
                assert current == (output / name).read_bytes(), name
                hashes[name] = sha256(current).hexdigest()
            base.save(HERE / "verification.json", dict(byte_identical=hashes, formal_engineering_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)

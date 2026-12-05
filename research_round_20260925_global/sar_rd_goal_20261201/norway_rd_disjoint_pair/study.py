"""Compare real slow-time pulse pairs with the original fixed Norway TOPS guide."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal.windows import dpss


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "norway_rd_window_robustness"
FILES = ("lock.json", "results.json")
CONSTRAINTS = ("near", "disjoint", "endpoints")
ADDED = tuple(f"hann_{choice}_{mean}" for choice in CONSTRAINTS for mean in ("mean", "geometric"))
SPECTRUM_PULSES = 128
STRIDE_PULSES = 16


def select_pairs(order):
    """Return positions in the guide order, independent of the projected powers."""
    n, k = order.shape
    if k != 16:
        raise ValueError("Expected 16 candidate spectra per projected subpoint.")
    near = np.broadcast_to([0, 1], (n, 2))
    endpoints = np.column_stack((order.argmin(axis=1), order.argmax(axis=1)))
    disjoint = np.empty((n, 2), dtype=np.intp)
    missing = np.ones(n, dtype=bool)
    ordered_pairs = sorted(combinations(range(k), 2), key=lambda pair: (sum(pair), pair[0]))
    for left, right in ordered_pairs:
        gap = abs(order[:, left] - order[:, right]) * STRIDE_PULSES
        use = missing & (gap >= SPECTRUM_PULSES)
        disjoint[use] = (left, right)
        missing[use] = False
        if not missing.any():
            return dict(near=near, disjoint=disjoint, endpoints=endpoints)
    raise ValueError("A subpoint does not have two non-overlapping 128-pulse windows.")


def pair_power(power, pairs):
    scores = {}
    for choice, ranks in pairs.items():
        a, b = np.take_along_axis(power, ranks, axis=1).T
        scores[f"hann_{choice}_mean"] = (a + b) / 2
        scores[f"hann_{choice}_geometric"] = np.sqrt(a) * np.sqrt(b)
    return scores


def read_prior():
    spec = spec_from_file_location("norway_prior_window_robustness", PRIOR / "study.py")
    prior = module_from_spec(spec)
    spec.loader.exec_module(prior)
    return prior


def run(project, data, output, prior, base):
    sys.path[:0] = [str(base.GATE), str(PUBLIC / "finnish_independent_sea")]
    from blind import apply_rules
    from search import suppress

    gaps = {choice: Counter() for choice in CONSTRAINTS}

    def aggregate(powers, order):
        pairs = select_pairs(order)
        for choice, ranks in pairs.items():
            frame = np.take_along_axis(order, ranks, axis=1)
            distance = abs(frame[:, 0] - frame[:, 1]) * STRIDE_PULSES
            if choice != "near" and np.any(distance < SPECTRUM_PULSES):
                raise ValueError("The disjoint control shares ADC pulses.")
            values, counts = np.unique(distance, return_counts=True)
            gaps[choice].update({int(gap): int(count) for gap, count in zip(values, counts, strict=True)})
        return pair_power(powers["hann"], pairs)

    tapers = dpss(128, 1.5, Kmax=2).astype(np.float32)
    original_gate = base.read(base.GATE / "lock.json")
    existing = base.read(prior.BASE / "lock.json")
    register = base.read(PUBLIC / "norway_rd_search" / "blind.json")
    peaks = defaultdict(list)
    groups = {g: base.evaluate(g, register, peaks, tapers, None, original_gate, window_aggregation=aggregate)
              for g in base.primary.GROUPS}
    assert groups == {int(g): record for g, record in existing["groups"].items()}
    area = register["union_km2"]
    assert area == existing["area_km2"]
    cuts = {f"classical_{arm}": {"z4": 4.0} for arm in (*base.ARMS, *ADDED)}
    counts, alarms = apply_rules(area, peaks, cuts)
    for arm in base.ARMS:
        key = f"classical_{arm}"
        assert counts[key] == existing["scores"][key]
    ordered = {name: np.asarray([(p[2], p[1], *p[-2:]) for p in suppress(peaks[name])], dtype="<f8").reshape(-1, 4)
               for name in cuts}
    base.save(output / "lock.json", dict(area_km2=area, groups=groups, scores=counts,
              protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
              full_order_hashes={k: sha256(v.tobytes()).hexdigest() for k, v in ordered.items()},
              projected_pair_separation_pulses={choice: dict(histogram) for choice, histogram in gaps.items()},
              gap_includes_background_subpoints=True,
              reference_read_before_lock=False, previous_counts_reproduced=True))
    print("Original scores reproduced and both pulse selections locked before AIS.", flush=True)
    prior.assess(project, data, output, alarms, ordered, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    prior = read_prior()
    base = prior.read_base()
    base.primary.modules(args.project, args.data)
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Existing pair results require --verify.")
    with TemporaryDirectory(prefix="replay_", dir=HERE) as work:
        output = Path(work)
        run(args.project, args.data, output, prior, base)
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


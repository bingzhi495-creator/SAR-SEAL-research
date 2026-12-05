"""Compare post-background score fusion on the full measured Norway search."""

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
FUSION = ("mean_score", "either_score", "both_scores")


def read_base():
    spec = spec_from_file_location("existing_norway_guide", BASE / "study.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fuse(fields):
    hann = fields["hann"]
    double = fields["dpss_two"]
    return dict(mean_score=(hann + double) / 2, either_score=np.maximum(hann, double),
                both_scores=np.minimum(hann, double))


def unique_positions(arrays):
    return np.unique(np.concatenate(arrays), axis=0)


def evaluate_reference(project, data, output, alarms, peaks, names, base):
    sys.path[:0] = [str(PUBLIC / "norway_focused_cnn"), str(PUBLIC / "north_atlantic_source_check")]
    from extended_reference import fetch
    from associate import associate

    assert not base.read(output / "lock.json")["reference_read_before_lock"]
    historical = data / "norway_focused_cnn/full_audited_water_reference/historical_vertices.json"
    assert historical.is_file() and not historical.is_symlink()
    reference, _, query = fetch(project, data)
    assert len(reference) == 4
    old = base.read(BASE / "results.json")["results"]

    def match(rows):
        return {str(r): len(associate(rows, reference, r)[0]) for r in RADII}

    result = {}
    for key, rows in alarms.items():
        result[key] = dict(alarms=len(rows), matched=match(rows[:, [0, 2, 3]]))
        if key in old and result[key] != old[key]:
            raise ValueError("The original guided association changed")
    ceilings = {}
    for branch, arm_set in (("original", base.ARMS), ("all", names)):
        arms = [f"classical_{arm}" for arm in arm_set]
        combined = {}
        for subset in ("z4", "low", "medium"):
            possibilities = unique_positions([alarms[f"{arm}__{subset}"][:, [0, 2, 3]] for arm in arms])
            combined[subset] = dict(distinct_geometry=len(possibilities), maximum_matches=match(possibilities))
        presuppression = unique_positions([np.asarray([(row[2], *row[-2:]) for row in peaks[arm]], dtype="f8")
                                           .reshape(-1, 3) for arm in arms])
        combined["before_spatial_suppression"] = dict(distinct_geometry=len(presuppression),
                                                       maximum_matches=match(presuppression))
        ceilings[branch] = combined
    base.save(output / "results.json", dict(reference_count=len(reference), reference_summary=query,
              results=result, oracle_candidate_union=ceilings,
              lock_sha256=sha256((output / "lock.json").read_bytes()).hexdigest(),
              full_vessel_truth_available=False, formal_engineering_scored=False))


def run(project, data, output, base):
    sys.path[:0] = [str(base.GATE), str(PUBLIC / "finnish_independent_sea")]
    from blind import apply_rules

    tapers = dpss(128, 1.5, Kmax=2).astype(np.float32)
    prior_guide = base.read(base.GATE / "lock.json")
    prior = base.read(BASE / "lock.json")
    register = base.read(PUBLIC / "norway_rd_search" / "blind.json")
    all_arms = (*base.ARMS, *FUSION)
    peaks = defaultdict(list)
    groups = {g: base.evaluate(g, register, peaks, tapers, None, prior_guide, score_fusion=fuse)
              for g in base.primary.GROUPS}
    assert groups == {int(g): info for g, info in prior["groups"].items()}
    area = register["union_km2"]
    assert area == prior["area_km2"]
    cuts = {f"classical_{arm}": {"z4": 4.0} for arm in all_arms}
    counts, alarms = apply_rules(area, peaks, cuts)
    for arm in base.ARMS:
        key = f"classical_{arm}"
        if counts[key] != prior["scores"][key]:
            raise ValueError(f"Original branch changed: {key}")
    base.save(output / "lock.json", dict(area_km2=area, groups=groups, scores=counts,
              ordered_alarm_sha256={name: sha256(v.astype("<f8").tobytes()).hexdigest()
                                    for name, v in sorted(alarms.items())},
              protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
              reference_read_before_lock=False, original_guided_baselines_reproduced=True))
    print("Original guided scores reproduced and full-area proposals frozen.", flush=True)
    evaluate_reference(project, data, output, alarms, peaks, all_arms, base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    base = read_base()
    base.primary.modules(args.project, args.data)
    sys.path.insert(0, str(args.project / "denmark_rd_blind_search"))
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Existing fusion results must be verified separately.")
    with TemporaryDirectory(prefix="replay_", dir=HERE) as work:
        output = Path(work)
        run(args.project, args.data, output, base)
        if args.verify:
            digests = {}
            for name in FILES:
                expected = (HERE / name).read_bytes()
                if (output / name).read_bytes() != expected:
                    raise ValueError(f"Independent result differs: {name}")
                digests[name] = sha256(expected).hexdigest()
            base.save(HERE / "verification.json", dict(byte_identical=digests, formal_engineering_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)

"""Verify the paired budget and summarize aggregate model outcomes."""

from hashlib import sha256
import json
from pathlib import Path

from objectives import RANKED_OBJECTIVES


HERE = Path(__file__).resolve().parent
POINT_STUDY = HERE.parent / "west_rd_signed_union"
POINTS = ("inherited_high", "inherited_strict", "july_high", "july_strict", "july_joint",
          "late_same132", "late_area", "late_area_precision90")
FIT_KEYS = ("fit_ships", "fit_explicit_nonship", "requested_rounds", "equivalent_exposures",
            "batch_size", "updates", "sample_slots", "parameters", "initial_lr", "final_lr",
            "exposure", "initial_parameters_sha256", "zero_initial_delta", "composition",
            "inherited_fit_labels", "seed_order")


def checked(directory, prefix):
    lock_name, result_name = (f"{prefix}{name}.json" for name in ("lock", "results"))
    receipt = json.loads((directory / f"{prefix}verification.json").read_bytes())
    contents = {}
    for name in (lock_name, result_name):
        content = (directory / name).read_bytes()
        assert sha256(content).hexdigest() == receipt["byte_exact"][name]
        contents[name] = json.loads(content)
    lock, result = contents[lock_name], contents[result_name]
    assert result["lock_sha256"] == receipt["byte_exact"][lock_name]
    assert all(d["formal_confirmation_scored"] is False for d in (receipt, lock, result))
    assert lock["late_reference_read_before_lock"] is False
    return lock, result


def compact(point):
    if point is None:
        return None
    breakdown = point["breakdown"]
    charges = dict(known_nonship=breakdown.get("explicit_nonship", 0),
                   unknown=breakdown.get("unmatched", 0),
                   duplicate=breakdown.get("duplicate", 0))
    assert sum(charges.values()) == point["fp"]
    return dict(matched=point["tp"], charged=point["fp"], **charges)


def summarize(rows, seeds):
    ensemble = rows["ensemble"]
    return dict(
        ensemble={point: compact(ensemble[point]) for point in POINTS},
        seed={str(seed): {point: compact(rows[str(seed)][point]) for point in POINTS} for seed in seeds},
        ensemble_corrections={key: sum(item[key] for item in ensemble["modifications"].values())
                              for key in ("scored", "raises", "lowers")})


def run():
    reference_lock, reference = checked(POINT_STUDY, "")
    origin = reference["report"]["baseline"]["ensemble"]
    fit = {key: reference_lock["training"][key] for key in FIT_KEYS}
    settings = ("actual_area_km2", "reference_ships", "match_radius_m",
                "whole_candidate_count", "allowed_charged_extra")
    geometry = {key: reference[key] for key in settings}
    report = {"point": summarize(reference["report"]["union_physical"], fit["seed_order"])}
    for objective in RANKED_OBJECTIVES:
        lock, result = checked(HERE, f"{objective}_")
        assert lock["objective"] == result["objective"] == objective
        assert lock["width"] == reference_lock["width"] == 1
        assert {key: lock["training"][key] for key in FIT_KEYS} == fit
        assert {key: result[key] for key in settings} == geometry
        assert lock["early_coverage"] == reference_lock["early_coverage"]
        assert result["coverage"] == reference["coverage"]
        assert result["report"]["baseline"]["ensemble"] == origin
        report[objective] = summarize(result["report"]["union_physical"], fit["seed_order"])
    summary = dict(budget=fit, geometry=geometry, measured=report,
                   original_scores={point: compact(origin[point]) for point in POINTS},
                   formal_confirmation_scored=False)
    output = HERE / "comparison.json"
    encoded = (json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if output.exists():
        assert output.read_bytes() == encoded
    else:
        output.write_bytes(encoded)


if __name__ == "__main__":
    run()


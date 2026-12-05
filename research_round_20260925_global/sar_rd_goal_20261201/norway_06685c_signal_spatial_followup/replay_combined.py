"""Combine locked signal gates and original-score 500 m suppression on one replay."""
import argparse
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ORIGINAL = BASE / "norway_06685c_blind_OS_CFAR"
DUPLICATES = BASE / "norway_06685c_blind_duplicate_burden"
SIGNAL = BASE / "norway_06685c_blind_signal_controls"
CHART = BASE / "norway_06685c_chart_controls"
CHART_JOIN = BASE / "norway_06685c_blind_chart_match" / "replay_match.py"


class Complete(Exception):
    """Leave the original detector only after the new follow-up is committed."""


def run(source, historical):
    native = runpy.run_path(str(ORIGINAL / "detect.py"))
    duplicate = runpy.run_path(str(DUPLICATES / "audit_duplicates.py"))
    signal = runpy.run_path(str(SIGNAL / "replay_signal.py"))
    m = native["M"]
    d = duplicate["digest"]
    canon = duplicate["canonical"]
    source_reader = native["S"].SOURCE
    read = source_reader.read
    fixed = json.loads((SIGNAL / "blind_signal.json").read_bytes())
    spatial = json.loads((DUPLICATES / "blind_duplicates.json").read_bytes())["summary"]["rules"]["all_500m"]
    fixed_outcomes = fixed["candidate_variants"]
    expected_source = fixed["original"]
    ratio_factors = {}
    checked = {}
    done = {}

    def captured(g, geo, prod, header, rc):
        original = native["detect_group"](g, geo, prod, header, rc)
        for _, _, start, k, r, _, _ in original[0]:
            key = (g, start, k, r)
            if key in ratio_factors:
                continue
            stats, _, _ = signal["measure_one"](rc, start, k, r, native["RSH"].tolist(), native["DSH"].tolist())
            if stats is None:
                raise ValueError("The original signal replay had complete measured support")
            ratio_factors[key] = stats
        return original

    def old_only(name, reconstructed):
        if name not in {"blind.json", "prelock.json"}:
            raise ValueError("Original evidence is read-only")
        previous = (ORIGINAL / name).read_bytes()
        if d(previous) != expected_source[name]:
            raise ValueError("The independently recorded original receipt changed")
        if name == "prelock.json":
            if canon(reconstructed) != previous:
                raise ValueError("Original prelock did not exactly reproduce")
        else:
            a, b = json.loads(previous), json.loads(canon(reconstructed))
            pa, pb = a.pop("geometry_receipts"), b.pop("geometry_receipts")
            if a != b:
                raise ValueError("Original blind output, scores or geometry readout changed")
            for x, y in zip(pa, pb, strict=True):
                fields = {k for k in set(x) | set(y) if x.get(k) != y.get(k)}
                if not fields <= {"bytes", "sha256", "http", "content_range"}:
                    raise ValueError("The original geometry sources or queries changed")
        checked[name] = d(previous)
        return checked[name]

    def read_public(*a, **k):
        return native["retry"](read, *a, **k)

    def followup(old, geo, data, original, eligible):
        fp = duplicate["fingerprint"]
        if len(checked) != 2 or fp(original) != expected_source["original_alert_array_sha256"]:
            raise ValueError("The shared original candidate array must reproduce before follow-up")
        gated = {
            label: [r for r in original if r[0] * ratio_factors[r[1:5]][label] > 1.]
            for label in ("range_os_at_same_doppler", "range_os_offset_doppler_sham")
        }
        only_geo, original_geo_drops = duplicate["suppress"](original, duplicate["nearby_candidates"](original), 500)
        if fp(only_geo) != spatial["retained_array_sha256"]:
            raise ValueError("The independent 808-candidate spatial control did not exactly reproduce")
        choices = {"original": (original, []), "only_500m_ground": (only_geo, original_geo_drops)}
        for label, rows in gated.items():
            if fp(rows) != fixed_outcomes[label]["anonymous_array_sha256"]:
                raise ValueError("A previously locked signal gate did not exactly reproduce")
            choices[label] = rows, []
            choices[label + "_then_500m"] = duplicate["suppress"](rows, duplicate["nearby_candidates"](rows), 500)
            allowed = set(rows)
            retained = [r for r in only_geo if r in allowed]
            choices["500m_then_" + label] = retained, []
        blind = dict(protocol_sha256=d((HERE / "PROTOCOL.md").read_bytes()), scene_union_km2=904.875,
                     original_cells=14478, original_receipts_checked=checked,
                     signal_controls_receipt_sha256=d((SIGNAL / "blind_signal.json").read_bytes()),
                     spatial_control_receipt_sha256=d((DUPLICATES / "blind_duplicates.json").read_bytes()),
                     chosen_after_prior_individual_analyses=True, reference_locations_already_read=False,
                     order_input_sizes={label: dict(signal_first_to_geometry=len(rows), geometry_first_to_signal=len(only_geo))
                                        for label, rows in gated.items()},
                     variants={key: duplicate["report"](rows, removed) for key, (rows, removed) in choices.items()})
        with patch.dict(duplicate["commit"].__globals__, {"HERE": HERE}):
            blind_sha = duplicate["commit"]("blind_combined.json", blind)
        print("Signal and ground outputs committed before new chart or AIS requests.", flush=True)
        _, extent, _ = m["old_regions"](old)
        track, ais_source = native["retry"](m["acquire"], extent)
        with patch.object(sys, "path", sys.path.copy()):
            chart = runpy.run_path(str(CHART / "check_historic_controls.py"))
        operation = runpy.run_path(str(CHART_JOIN))
        marks, _, _, chart_source = operation["load_marks"](
            chart, json.loads((CHART / "receipt.json").read_bytes()), native, old, eligible
        )
        results = {}
        with patch.dict(m, {"acquire": lambda region: (track, ais_source)}):
            for label, (rows, _) in choices.items():
                ais = native["assess"](old, geo, data, rows, eligible)
                results[label] = dict(
                    known_AIS=ais["current_physically_qualified_known_keys"], AIS=ais["prespecified_distances"],
                    chart=operation["match"](rows, marks),
                )
        done.update(blind_combined_sha256=blind_sha, comparisons=results, official_AIS_receipt=ais_source,
                    official_chart_receipt=chart_source, dated_fixed_marks=len(marks),
                    geometry_or_waveform_individuals_written=False, complete_population_truth=None)
        raise Complete

    try:
        overrides = {"detect_group": captured, "dump": old_only, "assess": followup}
        with patch.object(source_reader, "read", read_public), patch.dict(native["main"].__globals__, overrides):
            native["main"](source, historical)
    except Complete:
        pass
    if "comparisons" not in done:
        raise RuntimeError("The frozen combined comparison has no completed reference phase")
    with patch.dict(duplicate["commit"].__globals__, {"HERE": HERE}):
        return duplicate["commit"]("reference_comparison.json", done)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_source", type=Path)
    cli.add_argument("ordinary_historic_geometry", type=Path)
    x = cli.parse_args()
    print("Post-commit follow-up written", run(x.ordinary_source, x.ordinary_historic_geometry), flush=True)

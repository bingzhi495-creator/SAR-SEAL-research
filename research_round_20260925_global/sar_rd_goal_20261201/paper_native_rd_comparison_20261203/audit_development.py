"""Republish exact development comparisons, without reading waveform or per-object rows."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent


def load(name):
    p = PUBLIC / name
    return json.loads(p.read_bytes()), hashlib.sha256(p.read_bytes()).hexdigest()


def selected(entry):
    roles = {k:int(v) for k,v in entry["all_outputs"].items()}
    extras = sum(roles.get(v,0) for v in ("explicit_nonship","unmatched","duplicate"))
    score = entry["ranking"]
    at80 = score["first_group_at_recall80"]
    return dict(all_outputs=dict(ships=roles["tp"], extra=extras, roles=roles),
                point_ap=score["ap_step_noninterpolated"],
                first_at_80pct_recall=at80,
                no_final_gate_if_no_80pct_support=at80 is None)


def replay():
    name = "echo_native_confirmation/results.json"
    d, receipt = load(name)
    assert d["actual_raw_echo"] and d["no_focused_image_used"] and not d["formal_confirmation_scored"]
    arms = ("base","gate_phase64","gate_phase256","gate_reverse256","gate_incoherent256",
            "fit_phase64","fit_phase256","fit_incoherent256")
    scopes = {}
    for period in ("full","sub"):
        branch = d["pooled"][period]["compact"]
        scopes[period] = dict(
            candidates=branch["anchors"], reference_ships=branch["reference_ships"],
            area_km2=branch["area_km2"], arms={k:selected(branch["arms"][k]) for k in arms})
    full, sub = (scopes[k]["arms"] for k in ("full","sub"))
    assert full["base"]["first_at_80pct_recall"]["fp"] == 376
    assert full["gate_phase256"]["first_at_80pct_recall"]["fp"] == 349
    assert full["gate_incoherent256"]["first_at_80pct_recall"]["fp"] == 405
    assert full["gate_phase256"]["point_ap"] < full["gate_incoherent256"]["point_ap"]
    assert sub["gate_phase256"]["first_at_80pct_recall"]["tp"] == 27
    return dict(source=name, source_sha256=receipt, scopes=scopes,
                source_evaluation="already viewed ordinary development replay",
                external_paper_benchmark_has_run=False, formal_confirmation_scored=False)


if __name__ == "__main__":
    out = json.dumps(replay(), sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    file = HERE / "development_evidence.json"
    if file.exists():
        assert file.read_text(encoding="utf8") == out
    else:
        file.write_text(out, encoding="utf8", newline="\n")
    print("Verified original candidate, correct-phase and incoherent development comparisons")


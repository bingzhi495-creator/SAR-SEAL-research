"""Check the analysis commitments, published baselines, and optional new replays."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = ("protocol_lock.json", "blind.json", "results.json")
BRANCHES = ("published_background", "integer_bin", "physical_sign", "opposite_sign")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def assert_summaries(scene):
    root = HERE / scene
    p, b, r = (read(root / name) for name in FILES)
    assert p["protocol_sha256"] == sha(HERE / "PROTOCOL_ZH.md")
    assert p["study_sha256"] == sha(HERE / "study.py")
    assert p["phase_sha256"] == sha(HERE / "phase.py")
    assert p["before_ordinary_waveform_and_AIS"] and b["pre_reference"]
    assert b["protocol_sha256"] == sha(root / FILES[0])
    assert r["blind_sha256"] == sha(root / FILES[1])
    assert not r["formal_confirmation_scored"] and not r["raw_or_coordinates_persisted"]
    summaries = (b,) if scene == "norway" else b["groups"].values()
    for s in summaries:
        assert set(s["variants"]) == set(BRANCHES)
        assert s["published_candidate_count"] == s["variants"][BRANCHES[0]]["alarms"]
        ref = s["variants"]["integer_bin"]["alarms"]
        for arm,changes in s["changes_from_integer"].items():
            assert s["variants"][arm]["alarms"] == ref + changes["integer_restored"] - changes["integer_removed"]
    if scene == "norway":
        correct_prior = HERE.parent / "norway_06685c_civil_fixed_filters" / "lock.json"
        a = read(correct_prior)["variants"]
        assert p["published_prior_record_sha256"] == sha(correct_prior)
        assert b["variants"]["published_background"]["sha256"] == a["range_os_at_same_doppler"]["digest"]
        assert b["variants"]["integer_bin"]["sha256"] == a["same_range_and_phase"]["digest"]
        assert sum(v["objects"] for v in b["source"].values()) == 512
        assert sum(v["bytes"] for v in b["source"].values()) == 97_336_332
        for r_,out in r["by_radius"].items():
            assert set(out) == set(BRANCHES)
            assert abs(out["published_background"]["civil_matched_distance_m"]-68.798599) < 1.e-6
    else:
        correct_prior = HERE.parent / "baltic_44a7_cross_group_alarm_union" / "lock.json"
        assert p["published_prior_record_sha256"] == sha(correct_prior)
        assert [b["groups"][g]["area_km2"] for g in ("1","4")] == [206.875,412.625]
        assert [b["groups"][g]["published_candidate_count"] for g in ("1","4")] == [29,73]
        assert sum(v["source"]["bytes"] for v in b["groups"].values()) == 38_511_827
        assert sum(v["source"]["objects"] for v in b["groups"].values()) == 117
        assert [r["groups"][g]["branches"]["all"]["reference_count"] for g in ("1","4")] == [5,1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("norway","denmark"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    assert_summaries(args.scene)
    sources = {name:sha(HERE / args.scene / name) for name in FILES}
    if args.replay:
        assert all(sha(args.replay / name) == digest for name,digest in sources.items())
    info = dict(verified_sha256=sources, independent_replay_byte_exact=bool(args.replay),
                formal_confirmation_scored=False)
    print(json.dumps(info,sort_keys=True,indent=2))


if __name__ == "__main__":
    main()

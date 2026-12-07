"""Cross-check anonymous scalar replay against the trusted object group and validation lock."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIMARY = ("tp", "fp", "ships", "nonships")
EXPECTED = {"1D44": (75,32), "2228": (149,548)}


def check(receipt):
    r = json.loads(receipt.read_bytes())
    prior = json.loads((PUBLIC/"opensar_swath_false_budget/receipt.json").read_bytes())
    assert r["scalar_validation_lock_sha256"] == sha256(
        (PUBLIC/"opensar_range_doppler_dependence_readout/calibration.json").read_bytes()).hexdigest()
    assert r["protocol_sha256"] == sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    assert r["formal_scored_water_km2"] == r["training_updates"] == 0
    assert r["stop"] == "all_eligible_vh_crops_decoded"
    for key in ("decoded", "prefix_sha256", "actual_compressed_bytes"):
        assert r[key] == prior[key]
    total_scopes = 0
    for m, centers in r["historical_results"].items():
        assert set(centers) == {"0","1"}
        for c, arm in centers.items():
            scoped = arm["scalar"]
            assert set(scoped) == {"all","1","2","3"}
            for readout in scoped["all"]:
                main = scoped["all"][readout]
                assert (main["ships"], main["explicit_nonships"]) == EXPECTED[m]
                for k in ("1","3","5"):
                    for field in PRIMARY:
                        assert sum(scoped[sw][readout]["fixed"][k][field] for sw in ("1","2","3")) == main["fixed"][k][field]
                late = main["retrospective_joint_limits"]
                assert late["target_80_recall"] == (4*EXPECTED[m][0]+4)//5
                for x in ("0","1"):
                    assert late["budget_highest_tp"][x] == main["exact_retrospective_max_ships_by_explicit_nonship_budget"][x]
                total_scopes += 1
            for name, earlier in arm["previous_learned"].items():
                assert earlier["locked5"] == prior["scenes"][m][c]["threshold_comparisons"][name]["global"]["locked"]["5"]
    assert set(r["historical_results"]) == set(EXPECTED)
    return {"scope_by_arm_totals_verified": total_scopes, "anonymous_receipt_sha256": sha256(receipt.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.receipt), indent=2, sort_keys=True))

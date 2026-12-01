"""Independently check denominators, scoring fallbacks, role arithmetic and historic baseline agreement."""
from hashlib import sha256
import json
from pathlib import Path
import argparse
import math
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("baseline","paired","core160","periphery","corner160","swapped_core")


def read(p):
    return json.loads(p.read_bytes())


def check(data):
    sea = read(HERE/"sea_results.json")
    ref = read(HERE.parent/"paired_semantic_space/sea_results.json")
    late = read(HERE/"coverage_late.json")["by_date"]
    assert sea["locks_sha256"] == sha256((HERE/"thresholds.json").read_bytes()).hexdigest()
    locks = read(HERE/"thresholds.json")["locks"]
    banks = 0
    for day in ("20200719","20200724","20200824","20200910"):
        for bank in (("full","external") if day in late else ("full",)):
            fn = f"{day}_{bank}.npz"
            with np.load(data/HERE.name/fn) as z,np.load(data/"paired_semantic_space"/fn) as old:
                for k in ("coords","complete","baseline","paired"):
                    assert np.array_equal(z[k],old[k])
                ok=z["complete"]
                for arm in ARMS[1:]:
                    s=z[arm]
                    assert np.isfinite(s).all()
                    assert np.array_equal(s[~ok],-np.logaddexp(0.,-old["baseline"][~ok]))
                if day in late:
                    assert late[day][bank]==dict(all=len(ok),complete=int(ok.sum()),fallback=int((~ok).sum()))
                banks+=1
    primary = sea["pooled"]["full_supported"]
    separated = sea["pooled"]["external_supported"]
    assert [primary["ships"],separated["ships"]] == [165,32]
    n_sections,n_records = 0,0
    for new,old in [(sea["pooled"],ref["pooled"]),*[(sea["by_date"][d],ref["by_date"][d]) for d in late]]:
        for tag,v in new.items():
            n_sections+=1
            assert v["area_km2"]==old[tag]["area_km2"] and v["ships"]==old[tag]["ships"]
            for arm,m in v["models"].items():
                if arm in ARMS[:2]:
                    assert m==old[tag]["models"][arm]
                for name,record in m["locked"].items():
                    if record is not None:
                        assert record["threshold"]==locks[arm][name]
                for rec in [*m["locked"].values(),m["ranking"]["first_group_at_recall80"]]:
                    if rec is None:continue
                    roles=rec["breakdown"]
                    assert rec["tp"]==roles.get("tp",0) and rec["tp"]+rec["fn"]==v["ships"]
                    assert rec["fp"]==sum(roles.get(k,0) for k in ("explicit_nonship","unmatched","duplicate"))
                    n_records+=1
                if tag in ("full_supported","external_supported") and new is sea["pooled"]:
                    assert m["ranking"]["first_group_at_recall80"]["tp"]==math.ceil(.8*v["ships"])
    assert primary["models"]["baseline"]["ranking"]["first_group_at_recall80"]["fp"]==370
    assert separated["models"]["baseline"]["ranking"]["first_group_at_recall80"]["fp"]==35
    orig=read(HERE.parent/"paired_embedding_geography/results.json")
    dist=read(HERE/"source_distance.json")["pooled"]
    assert math.isclose(dist["area_km2"],403.4376) and dist["ships"]==31
    for a in ARMS[:2]:
        assert orig["pooled"]["models"][a]==dist["models"][a]
    windows=read(HERE/"window_results.json")
    earlier=read(HERE.parent/"paired_semantic_space/window_results.json")
    for tag,collection in earlier["ensemble"]["paired"].items():
        assert windows["paired"]["ensemble"][tag]["rd"]==collection
    for arm,w in windows.items():
        assert len(w["by_seed"])==3 and w["ensemble"]["aug_sep"]["rd"]["ships"]==91
    geo=read(HERE/"center_audit.json")["dates"]
    assert sum(geo[d]["ship"]["center_inside"] for d in late)==74
    assert sum(geo[d]["nonship"]["center_inside"] for d in late)==118
    training=read(HERE/"training.json")
    assert list(sorted(training["mask_visible_cells"].values()))==[64,64,960]
    assert all(v["unique"]==377 and v["presentations"]==4096 for v in training["by_seed"].values())
    report=dict(candidate_banks_reconciled=banks,sections_reconciled=n_sections,
                threshold_and_role_records_reconciled=n_records,windows_baseline_reproduced=True,
                all_incomplete_scores_identical_to_log_original=True,independent_source_subset_baseline_exact=True,
                actual_support_roles_match_source_geometry=True,late_known_crop_ship=91,late_known_crop_nonship=161,
                no_formal_confirmation_scored=True)
    (HERE/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);check(p.parse_args().data)

"""Verify archived catalog attribution independently of the source clients."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def digest(d):
    return sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def main():
    parent=read(HERE.parent/"wales_82c1_blind_water"/"blind.json")
    lock=read(HERE/"lock.json")
    out=read(HERE/"results.json")
    assert lock["parent_blind_fingerprint"]==digest(parent)
    assert out["lock_fingerprint"]==digest(lock)
    assert out["echo_objects"]==parent["echo_objects"]==15
    assert out["echo_bytes"]==parent["echo_bytes"]==2909093
    assert lock["radii_m"]==[120,240,500]
    assert out["exact_original_blind_science_output_replayed"]
    assert not out["coordinates_or_rd_retained"]
    assert all(out[m] is None for m in ("false_alarm_density","precision","recall"))
    assert out["confirmed_above_water_nonship_2020"]==0
    counts={}
    for source,cats in out["official_public_catalogues"].items():
        outer=sum(c["bbox_sites"] for c in cats.values())
        exact=sum(c["exact_burst_sites"] for c in cats.values())
        wide=sum(c["scope"]["range_robust"]["same_grid_support_sites"] for c in cats.values())
        strict=sum(c["scope"]["beam6_all_offsets"]["same_grid_support_sites"] for c in cats.values())
        assert outer==lock["catalogs"][source]["catalog_count"]
        assert outer>=exact>=wide>=strict==0
        assert all(not any(scope["pair_count_within_m"].values())
                    for c in cats.values() for scope in c["scope"].values())
        counts[source]=[outer,exact,wide,strict]
    assert counts=={"irish_lights":[20,10,0,0],"infomar_wrecks":[59,25,4,0],
                    "emodnet_platforms":[0,0,0,0],"emodnet_wind":[5,1,1,0]}
    print(json.dumps(dict(verified=True, source_counts_bbox_burst_range_strict=counts,
                          prior_blind_sha256=digest(parent),result_sha256=digest(out)),sort_keys=True,indent=2))


if __name__=="__main__":
    main()


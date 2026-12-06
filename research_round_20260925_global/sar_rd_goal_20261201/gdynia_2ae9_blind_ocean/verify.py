from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from study import HERE, run


def read(name):
    return json.loads((HERE/name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser=ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    lock,blind,reference=[read(x) for x in ("lock.json","blind.json","references.json")]
    assert lock["before_echo_or_reference"] and blind["before_chart_reference"]
    assert lock["protocol_sha256"]==digest(HERE/"PROTOCOL_ZH.md")
    assert blind["lock_sha256"]==digest(HERE/"lock.json")
    assert reference["blind_sha256"]==digest(HERE/"blind.json")
    assert not blind["candidate_positions_saved"] and not reference["identity_attribution"]
    assert reference["formal_metrics"] is None and blind["formal_metrics"] is None
    assert reference["source"]["fixed_lights"]==9
    assert lock["expected_wave_shape"]==[64,8928]
    for key,scope in lock["domains"].items():
        assert scope["area_km2"]==scope["water_cells"]*.0625
    objects=[e for e in blind["wave_source"] if e["data_class"]=="echo"]
    assert len(objects)==lock["planned_independent_echo_objects"]==6
    assert sum(e["bytes"] for e in objects)==1450301
    assert blind["numeric_checks"]["direct_inner_products"]==20
    paths=("lock.json","blind.json","references.json")
    if args.replay:
        with TemporaryDirectory(prefix="verified_gdynia_",dir=HERE) as f:
            target=Path(f)
            run(target)
            # The catalogue service may reserialize its metadata. Wave and fixed-light bytes and
            # all numerical geometry/detection values still must be exact.
            new=[json.loads((target/name).read_bytes()) for name in paths]
            for old, lately in zip([lock,blind,reference],new,strict=True):
                old.pop("official_input_receipts",None); lately.pop("official_input_receipts",None)
                old.pop("lock_sha256",None); lately.pop("lock_sha256",None)
                old.pop("blind_sha256",None); lately.pop("blind_sha256",None)
                assert old == lately
    result=dict(anonymous_offline_chain_verified=True,
                independent_replay_exact_geometry_wave_alerts_and_fixed_lights=args.replay,
                formal_confirmation_scored=False,
                digests={x:digest(HERE/x) for x in paths})
    (HERE/"verification.json").write_bytes((json.dumps(result,sort_keys=True,indent=2)+"\n").encode())
    print(result)


if __name__=="__main__":
    main()

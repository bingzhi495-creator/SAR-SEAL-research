"""Verify fixed settings, exact readouts and an independent public-source replay."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
CHECKER = runpy.run_path(str(HERE.parent/"wales_82c1_wavenet_native_control"/"verify.py"))
blob, need = CHECKER["blob"], CHECKER["need"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--replay", nargs=2, type=Path)
    args = parser.parse_args()
    lock, lock_sha = blob(HERE/"prelock.json")
    geometry, geo_sha = blob(HERE/"geometry.json")
    signal, sig_sha = blob(HERE/"signal.json")
    count = CHECKER["check"](geometry, signal, lock, lock_sha)
    need(count=={"mace_head":8,"amets_b":4},"Wrong two groups or read candidates")
    need(signal["operational_station_controls"]==2 and signal["verified_independent_echo_class_count"]==0,
         "This run did not independently label return identity")
    for name,q in signal["geometry"].items():
        station = q["station_reference"]
        before,after = station["bracketing_minus_radar_seconds"]
        need(-300<before<0<after<300 and station["actual_per_packet_buoy_gps"] is False
             and q["group"]==lock["sites"][name]["native_group"], "Wrong time or station scope")
        need(all(q["coast_eligible_station_and_controls"]), "A geographic control lost water support")
    digest = dict(prelock_sha256=lock_sha, geometry_sha256=geo_sha, signal_sha256=sig_sha,
                  study_sha256=sha256((HERE/"study.py").read_bytes()).hexdigest(),
                  verifier_sha256=sha256((HERE/"verify.py").read_bytes()).hexdigest(),
                  inherited_checker_sha256=sha256((HERE.parent/"wales_82c1_wavenet_native_control"/"verify.py").read_bytes()).hexdigest(),
                  actual_echo_bytes=signal["actual_echo_bytes"], verified_objects_by_site=count)
    out = HERE/"verification.json"
    if args.replay:
        replay_geometry, replay_geo_sha = blob(args.replay[0])
        replay_signal, replay_sig_sha = blob(args.replay[1])
        volatile = CHECKER["compare_replay"](geometry, signal, replay_geometry, replay_signal)
        replay = dict(anonymous_reread=True, fresh_geometry_sha256=replay_geo_sha, fresh_signal_sha256=replay_sig_sha,
                      all_scientific_values_and_echo_hashes_equal=True, volatile_catalogue=volatile)
        out.write_text(json.dumps(dict(digest=digest,replay=replay),indent=2)+"\n",encoding="utf-8",newline="\n")
    else:
        stored,_ = blob(out)
        need(stored["digest"]==digest and stored["replay"]["all_scientific_values_and_echo_hashes_equal"],
             "Release bytes differ from the independently verified evidence")
    print(json.dumps(digest))


if __name__=="__main__":
    main()

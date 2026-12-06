"""Check released receipts and, when supplied, a separate anonymous web replay."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def blob(name):
    data = Path(name).read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(geometry, signal, lock, lock_sha):
    need(signal["prelock_sha256"] == lock_sha, "Signal does not refer to the declared protocol")
    need({key: signal[key] for key in geometry} == geometry, "Signal and prior geometry disagree")
    cap = lock["limits"]
    need(sum(item["bytes"] for item in geometry["metadata_receipts"]) <= cap["max_total_metadata_bytes"],
         "Metadata budget exceeded")
    total = 0
    objects = {}
    for name, science in signal["science"].items():
        site = geometry["geometry"][name]
        need(abs(site["asf_raw_seconds"]) < .002 and site["site_nominal_gain_ranges_db"]["0"][0] > -6,
             "The exact geometry or nominal sweep checks changed")
        start, stop = site["row_interval"]
        nz, width = science["rd_shape"]
        need(stop-start == nz == science["iq_shape"][0] == lock["selection"]["pulses"] == 64
             and science["rd_nonzero"] == nz*width > 0, "Missing contiguous native RD bins")
        need(max(science["direct_relative_error"], science["parseval_relative_error"]) < 1e-11,
             "Numerical invariant failed")
        chunks = science["echo_proofs"]
        keys = [(int(chunk["url"].split("/")[-2]), int(chunk["url"].split("/")[-1])) for chunk in chunks]
        need([list(k) for k in keys] == site["planned_echo_chunks"] and len(keys)==len(set(keys)),
             "Signal access differs from the registered geometry")
        need(len(chunks) <= cap["max_echo_objects_per_site"] and all(chunk["http"] == 200 for chunk in chunks),
             "Unexpected block response or count")
        total += sum(chunk["bytes"] for chunk in chunks)
        objects[name] = len(chunks)
        trials = {(row["point"], row["clock"], row["origin_offset_m"]) for row in science["fixed_power_checks"]}
        need(len(trials) == len(science["fixed_power_checks"]) == 30, "Incomplete fixed point/clock/range controls")
    need(0 < total == signal["actual_echo_bytes"] <= cap["max_total_wire_echo_bytes"], "Echo budget exceeded")
    need(signal["scored_ship_count"] == signal["whole_water_truth_km2"] == 0, "Unexpected formal scores")
    return objects


def compare_replay(geometry, signal, geo_replay, sig_replay):
    need({key: sig_replay[key] for key in geo_replay} == geo_replay, "Replay outputs came from different runs")
    metadata = "metadata_receipts"
    need({k:v for k,v in geometry.items() if k != metadata} == {k:v for k,v in geo_replay.items() if k != metadata}
         and {k:v for k,v in signal.items() if k != metadata} == {k:v for k,v in sig_replay.items() if k != metadata},
         "Scientific values or immutable echo proofs changed in replay")
    changed = []
    for old, new in zip(geometry[metadata], geo_replay[metadata], strict=True):
        if old == new:
            continue
        need(old["url"] == new["url"] == "https://cmr.earthdata.nasa.gov/search/granules.json"
             and old.get("scientific_fields_sha256") and old["scientific_fields_sha256"] == new.get("scientific_fields_sha256")
             and old["query"] == new["query"] and old["http"] == new["http"] == 200,
             "An immutable source or official geometry field changed in replay")
        changed.append(dict(concept_id=old["query"]["concept_id"], scientific_fields_sha256=old["scientific_fields_sha256"],
                            raw_http_response_sha256=[old["sha256"], new["sha256"]]))
    return changed


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--geometry-replay", type=Path)
    arg.add_argument("--signal-replay", type=Path)
    arg.add_argument("--record", type=Path)
    cfg = arg.parse_args()
    lock, lock_sha = blob(HERE/"prelock.json")
    geometry, geo_sha = blob(HERE/"geometry.json")
    signal, signal_sha = blob(HERE/"signal.json")
    objects = check(geometry, signal, lock, lock_sha)
    has_replay = cfg.geometry_replay is not None
    need(has_replay == (cfg.signal_replay is not None), "Provide both receipts from a separate process")
    replay = {}
    if has_replay:
        geo_replay, geo_replay_sha = blob(cfg.geometry_replay)
        sig_replay, sig_replay_sha = blob(cfg.signal_replay)
        changed = compare_replay(geometry, signal, geo_replay, sig_replay)
        replay = dict(independent_anonymous_reread=True, geometry_sha256=geo_replay_sha,
                      signal_sha256=sig_replay_sha, unchanged_immutable_metadata_and_waveform_hashes=True,
                      mutable_catalogue_responses=changed,
                      all_scientific_values_equal=True)
    elif cfg.record is not None:
        raise ValueError("A publishable verification record requires the fresh independent public replay")
    result = dict(verified=True, geometry_sha256=geo_sha, signal_sha256=signal_sha, prelock_sha256=lock_sha,
                  code_sha256={p:sha256((HERE/p).read_bytes()).hexdigest() for p in ("measure.py", "verify.py")},
                  actual_echo_bytes=signal["actual_echo_bytes"], verified_objects_by_site=objects, replay=replay)
    if cfg.record:
        cfg.record.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    else:
        stored, _ = blob(HERE/"verification.json")
        need(all(result[key] == stored[key] for key in result if key != "replay")
             and stored["replay"]["independent_anonymous_reread"] is True
             and stored["replay"]["all_scientific_values_equal"] is True
             and stored["replay"]["unchanged_immutable_metadata_and_waveform_hashes"] is True,
             "Offline files are inconsistent with the independent replay proof")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

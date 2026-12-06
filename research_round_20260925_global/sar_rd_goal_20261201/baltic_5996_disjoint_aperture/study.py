"""Assess whether disjoint native pulse segments support the same RD peak."""

from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FULL = BASE / "baltic_5996_two_group_blind"
BUFFER = BASE / "baltic_full64_signal_validation"
ARMS = ("coincident_min", "separate_min", "coincident_mean")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(name, result):
    with (HERE / name).open("x", encoding="utf8") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


def compare_parts(first, second):
    axes = (-2, -1)
    return np.stack((np.minimum(first, second).max(axis=axes),
                     np.minimum(first.max(axis=axes), second.max(axis=axes)),
                     ((first + second) / 2).max(axis=axes)))


def norm_db(power, neighbors, eligible):
    out = np.full(power.shape, -np.inf)
    for i in np.flatnonzero(eligible):
        ref = np.median(power[..., neighbors[i]], axis=-1)
        if np.any(ref <= 0) or np.any(power[..., i] <= 0):
            raise ValueError("Nonpositive paired-aperture reference power")
        out[..., i] = 10*np.log10(power[..., i]/ref)
    return out


def observe(plan, attrs, headers, rc, pilot):
    _, _, xyz, start, neighbors, eligible, _, _ = plan
    h, tag, _, _ = headers
    orbit, _, _, carrier, *_ = attrs["production"]
    c = pilot["src"].C
    model = pilot["model"]
    n = pilot["N"]
    if n != 64:
        raise ValueError("Baseline and split apertures must have 64 actual samples")
    az = np.arange(n)
    pulse = start[:, None] + az
    first_tx = tag[pulse] - h["rank"]*h["pri"]
    sample_m = c/(2*model.FS)
    origin = .5*c*(h["rank"]*h["pri"]+h["swst"])
    shifts = np.arange(-1, 2)
    f = np.arange(-2, 3)
    taper = np.hanning(n//2)
    taper /= np.linalg.norm(taper)
    bank = np.tile(taper, 2)[:, None] * np.exp(-2j*np.pi*az[:, None]*f[None, :]/n)
    powers, all_checks = [], []
    for tx in (first_tx, first_tx-h["swst"]):
        first = np.linalg.norm(xyz[:, None, :]-orbit(tx), axis=-1)
        rx = tx+2*first/c
        for _ in range(4):
            rho = (first + np.linalg.norm(xyz[:, None, :]-orbit(rx), axis=-1))/2
            updated = tx+2*rho/c
            residual = np.max(abs(updated-rx))
            rx = updated
        if residual >= 2e-13:
            raise ValueError("Unbounded transmit/receive iteration residual")
        lag = np.rint((rho-origin)/sample_m).astype(int)[..., None]+shifts
        if lag.min()<0 or lag.max()>=rc.shape[1]:
            raise ValueError("Range support changed between full and disjoint apertures")
        phases = np.exp(4j*np.pi*carrier/c*(rho-rho.mean(axis=1, keepdims=True)))
        data = rc[pulse[..., None], lag]
        parts = (slice(0, n//2), slice(n//2, n))
        results = [np.einsum("npa,np,pd->nad", data[:, part], phases[:, part],
                             bank[part], optimize=False) for part in parts]
        for part, response in zip(parts, results, strict=True):
            for i in [0, len(data)//2, len(data)-1]:
                direct = np.sum(data[i, part, 1]*phases[i, part]*bank[part, 2])
                scale = np.sum(abs(data[i, part, 1]*bank[part, 2]))
                all_checks.append(float(abs(response[i, 1, 2]-direct)/scale))
        first_power, second_power = [abs(v)**2 for v in results]
        powers.append(compare_parts(first_power, second_power))
    if max(all_checks) >= 1e-14:
        raise ValueError("Separable readout did not reproduce direct sum")
    return norm_db(np.stack(powers, axis=1), neighbors, eligible), all_checks


def paired_summary(pilot, xy, old_calls, old_alarms, new_calls, new_alarms):
    arms = []
    for old, previous, new, current in zip(old_calls, old_alarms, new_calls, new_alarms, strict=True):
        fixed = new[:len(previous)]
        arms.append(dict(
            ten_db_alarms=len(current),
            original_alarms_exact=len(set(current) & set(previous)),
            original_alarms_paired_500m=pilot["match"](xy[current], xy[previous], 500),
            original_top12_paired_500m=pilot["match"](xy[new[:12]], xy[old[:12]], 500),
            equal_original_alarm_count=len(fixed),
            equal_count_paired_500m=pilot["match"](xy[fixed], xy[previous], 500)))
    return dict(by_clock=arms, dual_clock_identical_alarms=len(set(new_alarms[0]) & set(new_alarms[1])),
                dual_clock_top12_paired_500m=pilot["match"](xy[new_calls[0][:12]], xy[new_calls[1][:12]], 500))


def match_fixed(pilot, full, plans, alarm_sets, original):
    old = read(FULL/"reference_receipt.json")
    base = full["ref_overlay"](pilot, plans, original)
    if any(base["groups"][g] != old["groups"][str(g)] for g in full["G"]):
        raise ValueError("Full-aperture facility proximity changed")
    result = {}
    for key in ARMS:
        result[key] = full["ref_overlay"](pilot, plans, alarm_sets[key])["groups"]
    return dict(original=base["groups"], disjoint=result, formal_engineering_metrics=None)


def main():
    full = runpy.run_path(str(FULL/"run.py"))
    pilot = runpy.run_path(str(full["PILOT"]/"scan.py"))
    source = runpy.run_path(str(BUFFER/"validate_bursts.py"))
    attrs, headers, plans = full["get_geometries"](pilot)
    original_lock = read(FULL/"prelock.json")
    original_receipt = read(FULL/"blind_receipt.json")
    for g, plan in plans.items():
        base = original_lock["groups"][str(g)]
        if plan[-1]["cell_plan_sha256"] != base["cell_plan_sha256"] or len(plan[0]) != base["cells_eligible_for_local_score"]:
            raise ValueError("Official scan geometry did not match fixed antecedent")
    coverage = read(BASE/"baltic_rf_free_coverage"/"coverage.json")
    old_support = read(BASE/"baltic_sea_chunk_support"/"chunk_support.json")
    metadata = {r["group"]:r for r in coverage["groups"] if r["group"] in full["G"]}
    client = source["Reader"]()
    stock = {g:source["inventory"](client, g, old_support, metadata[g]) for g in full["G"]}
    for g, items in stock.items():
        if len(items)!=original_lock["per_group_object_count"][str(g)] or sum(items.values())!=original_lock["per_group_compressed_bytes"][str(g)]:
            raise ValueError("Changed public object budget")
    save("lock.json", dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), source_sha256=digest(Path(__file__)),
                          inherited_full_lock_sha256=digest(FULL/"prelock.json"),
                          raw_cap_bytes=full["CAP"], inherited_cell_geometry_exact=True,
                          threshold_db=10., aliases=list(ARMS), pulse_boundary=[0,32,64],
                          formal_confirmation_scored=False, followup_reference_not_read=True))
    print("Two disjoint halves locked; starting actual echo reads", flush=True)
    output, baseline, subsets = {}, {}, {key:{} for key in ARMS}
    for g in full["G"]:
        raw, receipts = source["acquire"](g, metadata[g], stock[g], 8)
        if not all(receipts[key]["state"]=="read_decoded" and receipts[key]["bytes"]==size for key,size in stock[g].items()):
            raise ValueError("A planned current echo object was incomplete")
        h = headers[g][0]
        times = np.arange(round(pilot["model"].FS*h["tx_pulse_length"]))/pilot["model"].FS
        chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*times+.5*h["tx_ramp_rate"]*times*times))/np.sqrt(len(times))
        rc, support, numeric = source["compress"](raw, np.ones(len(raw),bool), chirp)
        del raw
        assert bool(support.all()) and numeric["available_rc_lags_per_pulse"]==17218
        del support
        plan = plans[g]
        pilot["scan"].__globals__["Y0"] = 0
        watts = pilot["scan"](plan, attrs, headers[g], rc)
        orig, alarms, summary = full["summary"](pilot, watts, plan)
        established = original_receipt["groups"][str(g)]
        match = summary["candidate_array_nonlocation_commitment_sha256"] == established["candidate_array_nonlocation_commitment_sha256"]
        if not match or summary["ten_db_alarms"] != established["ten_db_alarms"]:
            raise ValueError("Baseline candidate digest or established count changed")
        baseline[g] = orig, alarms
        composite, direct = observe(plan, attrs, headers[g], rc, pilot)
        del rc
        spectra = {}
        for j, key in enumerate(ARMS):
            score = composite[j]
            calls = [pilot["suppress"](u, plan[1]) for u in score]
            hits = [a[score[k, a]>=pilot["LIMIT_DB"]] for k,a in enumerate(calls)]
            subsets[key][g] = calls, hits
            spectra[key] = paired_summary(pilot, plan[1], orig, alarms, calls, hits)
        output[g] = dict(original_candidate_digest_exact=match, area_km2=summary["actual_conditional_survey_km2"],
                         inherited_ten_db_alarms=summary["ten_db_alarms"], arms=spectra,
                         bytes_received=sum(r["bytes"] for r in receipts.values()), object_count=len(receipts),
                         compression_verify=numeric, independent_direct_sum_checks=len(direct),
                         max_relative_direct_delta=max(direct))
        print("group",g,"original",summary["ten_db_alarms"],"split",
              {key:[z["ten_db_alarms"] for z in val["by_clock"]] for key,val in spectra.items()},flush=True)
    save("alerts.json", dict(lock_sha256=digest(HERE/"lock.json"),groups=output,
                             inherited_full_alerts=digest(FULL/"blind_receipt.json"),
                             formal_confirmation_scored=False, candidate_coordinates_saved=False))
    references = match_fixed(pilot, full, plans, subsets, baseline)
    save("reference.json", dict(alerts_sha256=digest(HERE/"alerts.json"), **references))
    print("post-alert fixed proximity",references,flush=True)


if __name__ == "__main__":
    main()

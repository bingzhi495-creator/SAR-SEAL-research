"""Transfer the frozen Baltic native scan across two complete public conditional groups."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PILOT = BASE / "baltic_5996_group31_blind_pilot"
BUFFER = BASE / "baltic_full64_signal_validation"
GEOMETRY = BASE / "baltic_5996_whole_water_steering" / "audit.json"
G = (25, 31)
CAP = 81_558_617


def load(file):
    return json.loads(file.read_bytes())


def stamp(file):
    return sha256(file.read_bytes()).hexdigest()


def write(name,data):
    with (HERE/name).open("x",encoding="utf-8") as out:
        out.write(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def get_geometries(pilot):
    src = pilot["src"]
    old = load(GEOMETRY)
    real_ins = src.ins_successor

    def follow_existing_ins():
        try:
            return real_ins()
        except OSError:
            ins = old["nonproduction_instrument_successor"]
            assert ins["fully_read_exact_public_status"]==206 and ins["archive_bytes"]==614995
            return ins,dict(prior_public_document_read_verified=True,fresh_anonymous_read_failed=True,
                            historical_public_receipt_sha256=ins["archive_sha256"],url=ins["public_mpc_endpoint"])

    fns = {"production":src.production,"catalog":src.catalog,"chart":src.chart,"geoid":src.geoid,"eop":src.earth_orientation}
    with patch.object(src,"ins_successor",follow_existing_ins), ThreadPoolExecutor(max_workers=7) as pool:
        wait = {name:pool.submit(f) for name,f in fns.items()}
        packets = {g:pool.submit(src.packets,g) for g in G}
        attrs = {name:f.result() for name,f in wait.items()}
        headers = {g:f.result() for g,f in packets.items()}
    plans = {}
    fixed_component = pilot["largest_component"]

    def all_components(cells):
        cells = list(cells)
        _, n = fixed_component(cells)
        return sorted(cells), n

    for g in G:
        scope = pilot["select"].__globals__
        with patch.dict(scope, {"GROUP":g,"PULSE_BLOCKS":tuple(range(16)),"Y0":0,"Y1":1410,
                                "largest_component":all_components}):
            current = pilot["select"](attrs,headers[g])
        cell,_,_,_,_,eligible,_,detail = current
        expected = old["group_results"][str(g)]["resulting_cells"]["code_6_shared"]
        assert len(cell)==expected["cells"] and np.all(eligible)
        assert detail["alt_focused_clock_shared_gate_intersection"]==0
        largest, n = fixed_component(map(tuple,cell))
        detail["all_components_retained"] = detail.pop("location_count_in_largest_component")
        detail["location_count_in_largest_component"] = len(largest)
        assert n==detail["connected_components"]
        detail["grid_extent_xy_m"] = ((np.ptp(cell,axis=0)+1)*500).tolist()
        detail["model_instrument_parameter_read"] = attrs["production"][-1][1]
        plans[g] = current
    p25,p31 = (set(map(tuple,plans[g][0])) for g in G)
    assert not (p25&p31) and len(p25|p31)*.25==3153.75
    return attrs,headers,plans


def summary(pilot, wave, study):
    cells,xy,*_ = study
    calls = [pilot["suppress"](p,xy) for p in wave]
    alerts = [keep[wave[arm,keep]>=pilot["LIMIT_DB"]] for arm,keep in enumerate(calls)]
    stats = {"candidate_counts_nms":[len(x) for x in calls],"ten_db_alarms":[len(x) for x in alerts],
             "dual_clock_exact_alarm_overlap":len(set(alerts[0])&set(alerts[1])),
             "dual_clock_top12_pairing_at_500m":pilot["match"](xy[calls[0][:12]],xy[calls[1][:12]],500),
             "ten_db_raw_alarms_per_100_km2":[len(a)/(len(cells)*.25)*100 for a in alerts],
             "scoreable_cells":len(cells),"actual_conditional_survey_km2":len(cells)*.25}
    digest = sha256(b"".join(np.column_stack((cells[v],wave[arm,v])).astype("<f8").tobytes() for arm,v in enumerate(calls)))
    stats["candidate_array_nonlocation_commitment_sha256"] = digest.hexdigest()
    return calls, alerts, stats


def pilot_recheck(pilot,attrs,headers,rc):
    check = pilot["select"](attrs,headers)
    old_plan = load(PILOT/"prelock.json")
    assert check[-1]["cell_plan_sha256"]==old_plan["cell_plan_sha256"]
    power = pilot["scan"](check,attrs,headers,rc[pilot["Y0"]:pilot["Y1"]])
    _,_,stats = summary(pilot,power,check)
    expected = load(PILOT/"blind_receipt.json")
    baseline = expected["aggregate"]
    assert stats["ten_db_alarms"]==baseline["alerts_after_1km_nms"]
    assert stats["dual_clock_top12_pairing_at_500m"]==baseline["both_clocks_top12_pairs_500m"]
    return {"count_reproduced":True,"candidate_hash_equal":stats["candidate_array_nonlocation_commitment_sha256"]==expected["candidate_hash_sha256"],
            "counts":stats}


def ref_overlay(pilot,plans,results):
    former = pilot["previous"]["PRIMARY"]
    name = "in_force_2025_07_24"
    _,points,notice = former["notice"]((name,former["NOTICES"][name]))
    angular = pilot["src"].GEO.equal_area
    fixed = np.array([angular(p.x,p.y) for p in points])
    fixed_cells = np.floor(fixed/500).astype(int)
    out = {"legal_record":notice,"all_dated_facilities":len(points),"groups":{}}
    for g in G:
        cell,xy,*_ = plans[g]
        cell_set = set(map(tuple,cell))
        ref = fixed[np.array([tuple(c) in cell_set for c in fixed_cells])]
        calls,alerts = results[g]
        values = {str(t):[pilot["match"](xy[ls],ref,t) for ls in alerts] for t in (500,1000)}
        top = {str(t):[pilot["match"](xy[p[:12]],ref,t) for p in calls] for t in (500,1000)}
        out["groups"][g] = {"fixed_reference_in_scored_domain":len(ref),"fixed_near_alarm_by_tx":values,"fixed_near_top12_by_tx":top}
    ferry = BASE/"baltic_5996_cmems_ferrybox"/"receipt.json"
    f = load(ferry)
    assert set(f["groups"])=={"25","31"}
    out["prior_official_FerryBox_whole_archive_receipt_sha256"] = stamp(ferry)
    out["complete_concurrent_independent_ship_inventory"] = None
    out["formal_engineering_metrics"] = None
    out["private_atoms_or_targets_saved"] = 0
    return out


def run():
    pilot = runpy.run_path(str(PILOT/"scan.py"))
    source = runpy.run_path(str(BUFFER/"validate_bursts.py"))
    attrs,headers,plans = get_geometries(pilot)
    cover = load(BASE/"baltic_rf_free_coverage"/"coverage.json")
    earlier = load(BASE/"baltic_sea_chunk_support"/"chunk_support.json")
    groups = {r["group"]:r for r in cover["groups"] if r["group"] in G}
    reader = source["Reader"]()
    stock = {g:source["inventory"](reader,g,earlier,groups[g]) for g in G}
    planned = sum(sum(s.values()) for s in stock.values())
    assert planned==CAP
    lock = {"algorithm_protocol_digest":stamp(HERE/"PROTOCOL.md"),"executable_digest":stamp(Path(__file__)),
            "prior_fixed_detector_digest":stamp(PILOT/"scan.py"),"prior_water_domain_digest":stamp(GEOMETRY),
            "groups":{str(g):plans[g][-1] for g in G},"wave_inventory_bytes":planned,
            "listing_metadata_bytes":reader.used,"per_group_compressed_bytes":{g:sum(s.values()) for g,s in stock.items()},
            "per_group_object_count":{g:len(s) for g,s in stock.items()},"blind_before_compared_reference":True}
    write("prelock.json",lock)
    print("Metadata and geometry sealed",planned,[len(plans[g][0]) for g in G],flush=True)
    result, stats = {}, {}
    for g in G:
        raw,receipts = source["acquire"](g,groups[g],stock[g],8)
        assert all(receipts[k]["state"]=="read_decoded" and receipts[k]["bytes"]==stock[g][k] for k in stock[g])
        h = headers[g][0]
        tick = np.arange(round(pilot["model"].FS*h["tx_pulse_length"]))/pilot["model"].FS
        chirp = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*tick+.5*h["tx_ramp_rate"]*tick*tick))/np.sqrt(len(tick))
        rc, support, numeric = source["compress"](raw,np.ones(len(raw),bool),chirp)
        del raw
        assert bool(support.all()) and numeric["available_rc_lags_per_pulse"]==17218
        del support
        current = plans[g]
        with patch.dict(pilot["scan"].__globals__,{"Y0":0}):
            score = pilot["scan"](current,attrs,headers[g],rc)
        top, alarms, values = summary(pilot,score,current)
        values.update(range_compression=numeric,actual_raw_wave_bytes=sum(x["bytes"] for x in receipts.values()),
                      received_objects=len(receipts),science_source_complete=True)
        if g==31:
            values["pilot_region_control"] = pilot_recheck(pilot,attrs,headers[g],rc)
        stats[g] = values
        result[g] = top,alarms
        write(f"blind_group{g}.json",dict(prelock_sha256=stamp(HERE/"prelock.json"),group=g,aggregate=values))
        del rc
        print("Completed native blind scan",g,values["ten_db_alarms"],flush=True)
    xy25,xy31 = (plans[g][1] for g in G)
    raw_gaps = []
    for a,b in zip(result[25][1],result[31][1],strict=True):
        dist = cdist(xy25[a],xy31[b])
        raw_gaps.append(None if not dist.size else float(dist.min()))
    blind = {"prelock_sha256":stamp(HERE/"prelock.json"),"verified_group_receipts":{g:stamp(HERE/f"blind_group{g}.json") for g in G},
             "groups":stats,"raw_wave_total_bytes":sum(v["actual_raw_wave_bytes"] for v in stats.values()),
             "scored_nonoverlapping_area_km2":3153.75,"scored_cell_count":12615,
             "minimum_cross_group_alarm_gap_m":raw_gaps,"reference_timeseries_read_before_alarms":False,
             "external_coverage_conditionally_calibrated_only":True,"candidate_positions_saved":False}
    write("blind_receipt.json",blind)
    ref = ref_overlay(pilot,plans,result)
    ref["blind_receipt_sha256"] = stamp(HERE/"blind_receipt.json")
    write("reference_receipt.json",ref)
    print("Independent postblind overlap",ref["groups"],flush=True)


if __name__ == "__main__":
    run()

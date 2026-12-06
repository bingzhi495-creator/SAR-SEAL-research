"""April IW2 groups 15 and 18: fixed public native waveform study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
from time import sleep
from types import FunctionType
from unittest.mock import patch

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREVIOUS = BASE / "denmark_0674b9_groups21_24_blind_rd"
GROUPS = (15, 18)
STEP = 250
CAP = 32 << 20


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def file_digest(path):
    return digest(path.read_bytes())


def save(output, name, value, normalized_transport=False):
    path = output / name
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != payload:
        if normalized_transport and normalize(read(path)) == normalize(value):
            return file_digest(path), False
        raise ValueError(f"Repeated derivation differed: {path}")
    if not path.exists():
        path.write_bytes(payload)
    return digest(payload), True


def modules():
    fixed = runpy.run_path(str(PREVIOUS / "study.py"))
    old = runpy.run_path(str(fixed["PRIOR"] / "study.py"))
    b27 = runpy.run_path(str(fixed["STUDY27"]))
    n27 = runpy.run_path(str(b27["GEOMETRY"] / "study.py"))
    prior = runpy.run_path(str(n27["ORIG"] / "study.py"))
    gate = runpy.run_path(str(fixed["GATE"]))
    transfer = runpy.run_path(str(b27["TRANSFER"]))
    nor = runpy.run_path(str(b27["BLIND"]))
    dan = runpy.run_path(str(prior["MEASURE"] / "measure_iw2.py"))
    return fixed, old, b27, n27, prior, gate, transfer, nor, dan


def retry(read_function, *args, **kwargs):
    for delay in (2, 5, 10, None):
        try:
            return read_function(*args, **kwargs)
        except (requests.RequestException, RuntimeError, ValueError) as error:
            intermittent_status = re.search(r"\b(?:408|429|500|502|503|504)\b", str(error))
            if delay is None or isinstance(error, ValueError) and not intermittent_status:
                raise
            sleep(delay)


def prepare(dep, chart):
    fixed, old, b27, n27, _, gate, transfer, nor, dan = dep
    src, geo = dan["src"], dan["geo"]
    admission = read(old["ADMIT"] / "admission.json")
    guarded_nor = nor | {"RSH": np.array([-gate["GUARD"], gate["GUARD"]])}
    with ThreadPoolExecutor(max_workers=3) as pool:
        production_future = pool.submit(dan["production"])
        footprints = {g: pool.submit(n27["footprint"],dan,admission["exact_cmr"][str(g)]) for g in GROUPS}
        native = {g: old["read_exact_header"](dan, admission, g) for g in GROUPS}
        production = production_future.result()
    sources, receipt = {}, {}
    for group in GROUPS:
        n = native[group]
        footprint, utc, official = footprints[group].result()
        if abs(n["t"][0] - utc) > .002:
            raise ValueError("ASF and header clocks describe different geometry")
        ocean, chart_receipt = geo.load_ocean(chart, footprint.bounds)
        central = round(admission["header_conditioned_beam_areas_km2"][str(group)]["250"] / .0625)
        grid, windows, origin = old["group_windows"](
            geo, production, n, geo.grid(footprint, ocean, STEP), central)
        measured = fixed["complete_guard_cells"](geo, transfer, n, production, grid,
                                                      origin, nor, gate["GUARD"])
        plans = b27["qualify_plans"](dan, transfer, guarded_nor, n, production, measured, origin)
        if (not measured or sum(len(p["bounds"]) for p in plans.values()) != len(measured)
                or any(len(p["bounds"]) != len(p["cells"]) for p in plans.values())):
            raise ValueError(f"No fully supported fixed scan found for group {group}")
        sizes, catalogue = b27["inventory"](src, n)
        objects = {point for plan in plans.values() for point in plan["pieces"]}
        nbytes = sum(sizes[point] for point in objects)
        if not 0 < nbytes <= CAP or len(objects) != sum(len(plan["pieces"]) for plan in plans.values()):
            raise ValueError(f"Public object plan violates the fixed budget for group {group}: {nbytes}")
        sources[group] = (n, measured, origin, plans, sizes, objects)
        receipt[group] = dict(
            previous_central_cells=central, geometry_cells=len(grid), geometry_windows=windows,
            geometry_sha256=b27["fingerprint"](sorted((x,y,s) for (x,y),(_,s) in grid.items())),
            projective_supported_cell_sha256=b27["fingerprint"](sorted(measured)),
            chart=chart_receipt, supported_cells=len(measured), planned_public_echo_bytes=nbytes,
            planned_raw_objects=len(objects), metadata=n["bytes"]+[official], catalogue=catalogue,
            per_window={s:dict(cells=len(w["cells"]),objects=len(w["pieces"])) for s,w in plans.items()},
            measured_opportunity_plan_sha256=b27["fingerprint"]([(s,w["bounds"].tolist()) for s,w in plans.items()]),
            object_plan_sha256=b27["fingerprint"](sorted((y,x,sizes[y,x]) for y,x in objects)))
    return production, sources, receipt


def overlap(dep, chart, new):
    fixed, old, b27, n27, _, gate, transfer, nor, dan = dep
    with ThreadPoolExecutor(max_workers=2) as pool:
        group27 = pool.submit(b27["geometry"],n27,dan,chart)
        _, old_sources, _, old_two_count = fixed["prepare"](old,b27,n27,dan,chart,transfer,nor,gate)
        n27p, prod27, mask27, origin27, _, _ = group27.result()
    groups = {number:set(src[1]) for number,src in old_sources.items()}
    qual27 = b27["qualify_plans"](dan,transfer,nor,n27p,prod27,mask27,origin27)
    groups[27] = set(mask27)
    if len(groups[27]) != sum(len(v["bounds"]) for v in qual27.values()):
        raise ValueError("Previously qualified group 27 does not reproduce")
    packed_grid = read(transfer["GRID"])
    offsets = np.array([[-125,-125],[-125,125],[125,-125],[125,125]])
    for number in (30,33):
        raw = np.asarray(packed_grid["bursts"][str(number)]["parent_centers_m"])
        groups[number] = set(map(tuple,np.floor_divide((raw[:,None,:]+offsets).reshape(-1,2),STEP)))
    old_union = set.union(*groups.values())
    if len(groups[21]|groups[24]) != old_two_count or len(old_union) != 4104:
        raise ValueError("Prior exact five-group union did not reproduce")
    groups.update({g:set(ss[1]) for g,ss in new.items()})
    fresh = set.union(*(groups[g] for g in GROUPS))
    return dict(prior_cells=len(old_union), fresh_union_cells=len(fresh),
        newly_supported_unique_cells=len(fresh-old_union), cross_union_overlap_cells=len(fresh&old_union),
        combined_unique_cells=len(fresh|old_union), combined_unique_km2=len(fresh|old_union)*.0625,
        new_unique_km2=len(fresh-old_union)*.0625,
        pairwise_same_cell_counts={f"{a}_{b}":len(groups[a]&groups[b]) for a,b in combinations(sorted(groups),2)},
        by_group_cells={g:len(v) for g,v in groups.items()},
        previous_overlap_receipt_sha256=file_digest(PREVIOUS/"overlap_receipt.json"),
        previous_detector_or_truth_replayed=False)


def normalize(value):
    # CMR concept search transport includes mutable request metadata. Its derived
    # inventory, support and packet plans remain checked, including source path and byte count.
    result = json.loads(json.dumps(value))
    return result


def run(args):
    dep = modules()
    fixed, old, b27, n27, prior, gate, transfer, nor, dan = dep
    src = dan["src"]
    src_read = src.read
    with TemporaryDirectory(prefix="public-ocean-", dir=HERE) as temporary:
        chart = args.ocean
        with patch.object(src, "read", lambda *a,**k: retry(src_read, *a, **k)):
            if chart is None:
                chart = Path(temporary) / "ocean.geojson"
                chart.write_bytes(src.read(src.OCEAN_GIT, 10_200_000, class_="cartographic"))
            production, sources, receipts = prepare(dep, chart)
            union = len(set.union(*(set(v[1]) for v in sources.values())))
            if args.overlap:
                checks = overlap(dep, chart, sources)
                lock = read(HERE/"prelock.json")
                for g in GROUPS:
                    current = receipts[g]["projective_supported_cell_sha256"]
                    if current != lock["groups"][str(g)]["projective_supported_cell_sha256"]:
                        raise ValueError("New coverage differs from locked support")
                save(HERE, "overlap.json", dict(prelock_sha256=file_digest(HERE/"prelock.json")) | checks)
                print(checks, flush=True)
                return
            referents = [PREVIOUS/"study.py", fixed["PRIOR"]/"study.py", old["ADMIT"]/"admission.json",
                         fixed["STUDY27"],fixed["GATE"],b27["TRANSFER"],b27["BLIND"]]
            lock, _ = save(HERE, "prelock.json", dict(
                protocol_sha256=file_digest(HERE/"PROTOCOL_ZH.md"),
                source_sha256=file_digest(Path(__file__)), groups=receipts, production=production["receipts"],
                referents={str(p.relative_to(BASE)):file_digest(p) for p in referents},
                supported_union_cells=union, supported_union_km2=union*.0625, cap_per_group_bytes=CAP,
                waveform_or_ais_before_plan=False, both_groups_same_earlier_acquisition=True))
            print("Frozen", [(g,v["supported_cells"],v["planned_raw_objects"],
                  v["planned_public_echo_bytes"]) for g,v in receipts.items()], flush=True)
            if args.lock_only:
                return
            with ThreadPoolExecutor(max_workers=2) as pool:
                waves = {g:pool.submit(fixed["scan_group"],g,b27,nor,gate,transfer,dan,src,
                                       production,sources[g]) for g in GROUPS}
                outputs = {g:job.result() for g,job in waves.items()}
        raw = {g:result[0] for g,result in outputs.items()}
        aggregate = {g:result[1] for g,result in outputs.items()}
        candidates, final, per_group = {}, {}, {g:{} for g in GROUPS}
        for name in raw[GROUPS[0]]:
            candidates[name], final[name] = nor["dedup"]([r for g in GROUPS for r in raw[g][name]])
            final[name]["alarm_sha256"] = transfer["array_digest"](candidates[name])
            for g in GROUPS:
                per_group[g][name], stats = nor["dedup"](raw[g][name])
                aggregate[g].setdefault("arms", {})[name] = stats
        blind, _ = save(HERE, "blind.json", dict(prelock_sha256=lock, by_group=aggregate, final=final,
            union_native_scored_cells=union, union_native_scored_km2=union*.0625, before_ais=True,
            individual_alert_positions_saved=False))
        print("Frozen blind", blind, {k:v["final_blind_alerts"] for k,v in final.items()}, flush=True)
        ais = fixed["ais_results"]
        ais = FunctionType(ais.__code__, ais.__globals__ | {"GROUPS":GROUPS})
        result = ais(old, prior, transfer, args.ais, sources, src.EPOCH.timestamp(), candidates, per_group)
        save(HERE, "ais.json", dict(blind_sha256=blind) | result)
        print("Strict AIS", result["union"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ais",type=Path)
    cli.add_argument("--ocean",type=Path)
    cli.add_argument("--overlap",action="store_true")
    cli.add_argument("--lock-only",action="store_true")
    args = cli.parse_args()
    if not (args.overlap or args.lock_only) and args.ais is None:
        cli.error("--ais is required for a full run")
    run(args)

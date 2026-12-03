"""Transport and decode verified relevant geometry and ordinary AIS identities in memory."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests
import shapely
from urllib3.exceptions import HTTPError

from read_morning import CENTER,ETAG,HERE,PUBLIC,STEM,projected_file,sparse
from aug26_score import original

sys.path.insert(0,str(PUBLIC/"charleston_aug26_complete_brackets"))
from bracket_score import audit_brackets

PAD=.018
WORKERS=12
LOCAL_LIMIT=20_000


@dataclass
class Points:
    offsets: object
    times: object
    x: object
    y: object


def publish(filename,record):
    path=HERE/filename
    interim=path.with_suffix(".tmp")
    interim.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    interim.replace(path)


def acquire_outline():
    ref=PUBLIC/"charleston_capella_august_admission"/"aug11_replay.json"
    fixed=next(r for r in json.loads(ref.read_bytes())["case_results"] if r["stem"]==STEM)
    if fixed["pvp_utc"][1]!=CENTER:
        raise ValueError("Morning clock differs from the previous official Capella witness")
    retries=[]
    for _ in range(3):
        try:
            _,outline,_,_,clock=original.all_ais.get_outline(fixed)
            return fixed,outline,clock,retries
        except (requests.RequestException,HTTPError,TimeoutError) as err:
            retries.append(type(err).__name__)
    raise TimeoutError(f"Morning official common outline unreachable: {retries}")


def stream_columns(url,ordered,deadline,handler,progress):
    started=time.monotonic()
    order=[]
    cells={}
    sizes={}
    source={}
    for col in ordered:
        key=col.group,col.col
        bundle=[sparse.Part(col.group,col.col,i,min(i+sparse.SPAN,col.stop))
                for i in range(col.start,col.stop,sparse.SPAN)]
        cells[key]=bundle
        order.extend(bundle)
        sizes[key]=col.length
        source[key]=col
    fragments={p.start:bytearray() for p in order}
    received=Counter()
    errors=Counter()
    done=set()
    requests_count=total=last_notice=recovered=0

    def receipt():
        return dict(accepted_bytes=total,expected_bytes=sum(sizes.values()),requests=requests_count,
                    range_errors=dict(errors),bytes_recovered_from_second_pass=recovered,
                    elapsed_seconds=round(time.monotonic()-started,3),
                    parts=[dict(group=p.group,column=p.col,expected_bytes=p.length,
                                accepted_bytes=received[(p.group,p.col)],complete=(p.group,p.col) in done)
                           for p in ordered],complete=len(done)==len(ordered))

    with ThreadPoolExecutor(WORKERS) as busy:
        for turn in range(2):
            if time.monotonic()>=deadline:
                break
            todo={p.start:sparse.Part(p.group,p.col,p.start+len(fragments[p.start]),p.stop)
                  for p in order if (p.group,p.col) not in done and len(fragments[p.start])<p.length}
            jobs={busy.submit(sparse.get_exact,url,span,deadline):i for i,span in todo.items()}
            if not jobs:
                break
            for f in as_completed(jobs):
                origin=jobs.pop(f)
                asked,data,n,why=f.result()
                if asked.start!=origin+len(fragments[origin]) or len(data)>asked.length:
                    raise ValueError("Suffix response would overlap the staged verified span")
                fragments[origin].extend(data)
                key=(asked.group,asked.col)
                received[key]+=len(data)
                total+=len(data)
                requests_count+=n
                errors.update(why)
                if turn:
                    recovered+=len(data)
                if total>=last_notice+2_097_152:
                    last_notice=total
                    print(f"Morning active stage accepted {total} authenticated bytes",flush=True)
                if received[key]==sizes[key]:
                    series=[(p.start,fragments[p.start]) for p in cells[key]]
                    handler(source[key],series)
                    done.add(key)
                    for p in cells[key]:
                        del fragments[p.start]
                    progress(receipt())
    final=receipt()
    progress(final)
    return final


def geometry_rows(payload,g,offsets,dates,outline,clock):
    west,south,east,north=outline.bounds
    t0,center,t1=(v.tz_localize(None).to_datetime64() for v in clock)
    row=0
    stats=dict(rows_decoded=0,time_window_rows=len(offsets),invalid_time_window_points=0,
               expanded_scope_rows=0,footprint_rows=0,direct_interval_rows=0,nearest_30s_rows=0)
    local_offsets,local_times,local_x,local_y=[],[],[],[]
    for batch in payload.iter_batches(batch_size=65536,row_groups=[g],columns=["geometry"],use_threads=False):
        stop=row+len(batch)
        a,b=np.searchsorted(offsets,[row,stop])
        if b>a:
            values=batch.column(0).take(offsets[a:b]-row).to_pylist()
            points=shapely.from_wkb(values,on_invalid="ignore")
            x,y=shapely.get_x(points),shapely.get_y(points)
            good=np.isfinite(x)&np.isfinite(y)
            stats["invalid_time_window_points"]+=int((~good).sum())
            local=np.flatnonzero(good&(west-PAD<=x)&(x<=east+PAD)&(south-PAD<=y)&(y<=north+PAD))
            inside=local[shapely.covers(outline,points[local])]
            when=dates[a:b][inside]
            stats["expanded_scope_rows"]+=len(local)
            if stats["expanded_scope_rows"]>LOCAL_LIMIT:
                raise ValueError("Fixed regional memory guard exceeded")
            stats["footprint_rows"]+=len(inside)
            stats["direct_interval_rows"]+=int(((t0<=when)&(when<=t1)).sum())
            stats["nearest_30s_rows"]+=int((abs(when-center)<=np.timedelta64(30,"s")).sum())
            if len(local):
                local_offsets.append(offsets[a:b][local])
                local_times.append(dates[a:b][local])
                local_x.append(x[local])
                local_y.append(y[local])
        row=stop
    if row!=payload.metadata.row_group(g).num_rows:
        raise ValueError("Geometry did not decode the complete declared row-group length")
    stats["rows_decoded"]=row
    concatenate=lambda v,dtype: np.concatenate(v) if v else np.array([],dtype=dtype)
    return stats,Points(concatenate(local_offsets,"int64"),concatenate(local_times,"datetime64[ns]"),
                        concatenate(local_x,"float64"),concatenate(local_y,"float64"))


def read_identity_column(payload,g,name,offsets):
    row=0
    values=[]
    for batch in payload.iter_batches(batch_size=65536,row_groups=[g],columns=[name],use_threads=False):
        stop=row+len(batch)
        i,j=np.searchsorted(offsets,[row,stop])
        if j>i:
            values.extend(batch.column(0).take(offsets[i:j]-row).to_pylist())
        row=stop
    if row!=payload.metadata.row_group(g).num_rows or len(values)!=len(offsets):
        raise ValueError("A projected identity array cannot be paired to complete local geometry")
    return values


def spatial_and_identity(url,metadata,planned,positions,deadline):
    started=time.monotonic()
    fixed,outline,clock,retries=acquire_outline()
    active=sorted((g for g,(i,_) in positions.items() if len(i)),key=lambda g:(-len(positions[g][0]),g))
    local={}
    counts={}
    geometry_source=[next(p for p in planned if p.group==g and p.col=="geometry") for g in active]
    print(f"Morning geometry for active groups {active}, {sum(p.length for p in geometry_source)} B.",flush=True)

    def geom_action(part,spans):
        i,t=positions[part.group]
        values,points=geometry_rows(projected_file(spans,metadata),part.group,i,t,outline,clock)
        counts[str(part.group)]=values
        local[part.group]=points
        print(f"Morning geometry group {part.group}: {values['expanded_scope_rows']} expanded, {values['footprint_rows']} in footprint.",flush=True)

    def geom_progress(tally):
        publish("geometry_stage.json",dict(source_etag=ETAG,active_groups=active,transport=tally,groups=counts))

    geom=stream_columns(url,geometry_source,deadline,geom_action,geom_progress)
    scope_geometry=geom["complete"] and not any(v["invalid_time_window_points"] for v in counts.values())
    result=dict(geometry_transport=geom,geometry_groups=counts,complete_geometric_scope=scope_geometry,
                outline_access_retries=retries,active_groups=active,
                footprint_access="public CPHD∩GEC outline at the previously verified pulse clock",
                prior_modeled_common_water_area_km2=fixed["modeled_water_area_km2"],
                complete_admission_reference_scope=False,modeled_common_water_scored=False)
    if not scope_geometry:
        return result
    result["raw_footprint_rows"]={k:sum(v[k] for v in counts.values())
                                 for k in ("footprint_rows","direct_interval_rows","nearest_30s_rows")}
    need={g for g,x in local.items() if len(x.offsets)}
    plan=[p for p in planned if p.group in need and p.col in {"mmsi","vessel_type"}]
    ids={}
    print(f"Morning identity classes for nonempty expanded groups {sorted(need)}, {sum(p.length for p in plan)} B.",flush=True)

    def id_action(part,spans):
        group=part.group
        ids[(group,part.col)]=read_identity_column(projected_file(spans,metadata),group,part.col,local[group].offsets)

    def id_progress(tally):
        publish("identity_stage.json",dict(source_etag=ETAG,expanded_nonempty_groups=sorted(need),transport=tally))

    identity=stream_columns(url,plan,deadline,id_action,id_progress)
    result["identity_transport"]=identity
    if not identity["complete"]:
        return result
    grouped=defaultdict(list)
    by_group={}
    skipped=0
    for g in sorted(need):
        rows=defaultdict(list)
        x=local[g]
        for token,c,stamp,lon,lat in zip(ids[g,"mmsi"],ids[g,"vessel_type"],x.times,x.x,x.y,strict=True):
            label="" if token is None else str(token)
            if len(label)!=9 or not label.isdecimal() or label[0] not in "234567":
                skipped+=1
                continue
            ping=(pd.Timestamp(stamp).tz_localize("UTC"),float(lon),float(lat),int(c) if c is not None else 0,None)
            rows[label].append(ping)
            grouped[label].append(ping)
        by_group[g]=rows
    roles=original.all_ais.evaluate(grouped,outline,None,None,clock)
    independent,conflicts=audit_brackets(by_group,outline,clock)
    for n in (60,120):
        if independent[str(n)]["interpolated_inside_footprint"]!=roles["by_role"][f"bracket_{n}s"]["in_footprint"]:
            raise ValueError("Independent same-identity bracket geometry disagrees")
    if conflicts!=roles["class_or_duplicate_position_conflicts"]:
        raise ValueError("Independent identity conflict test disagrees")
    tight=roles["distinct_tight_footprint"]
    print("Morning complete anonymous roles", {k:v["in_footprint"] for k,v in roles["by_role"].items()},
          f"strict footprint {tight}",flush=True)
    result.update(complete_admission_reference_scope=True,anonymous_reference_roles=roles,
                  independent_bracket_recheck=independent,groups_with_scoped_station_rows=sorted(need),
                  geometry_and_identity_elapsed_seconds=round(time.monotonic()-started,3),
                  vessel_station_aggregation_count=len(grouped),excluded_non_ship_station_rows=skipped,
                  tight_modeled_water_reference_ceiling=tight,eligible_at_footprint_ceiling=tight>=4)
    return result

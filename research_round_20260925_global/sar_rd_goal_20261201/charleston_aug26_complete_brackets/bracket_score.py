"""Join anonymous Cape Charleston AIS brackets across all authenticated active row groups."""
from collections import Counter,defaultdict
import json
from math import isfinite

from shapely.geometry import Point

from read_brackets import COLUMNS, PREV, STEM, ETAG, GROUPS, CENTER, sparse
from aug26_score import acquisition, original
import targeted_score as selector

LIMITS=(60,120)


def audit_brackets(by_source,outline,clock):
    """Independently tally the same geometric bracket rule and endpoint source overlap."""
    center=clock[1]
    per_id=defaultdict(list)
    for group,rows in by_source.items():
        for identity,reports in rows.items():
            for report in reports:
                per_id[identity].append((group,report))
    audit={limit:Counter() for limit in LIMITS}
    conflicts=0
    for rows in per_id.values():
        by_time=defaultdict(list)
        class_signature={r[3]//10 for _,r in rows if 20<=r[3]<=99}
        for group,r in rows:
            by_time[r[0]].append((group,r))
        if len(class_signature)>1 or any(len({r[1:3] for _,r in peers})>1 for peers in by_time.values()):
            conflicts+=1
            continue
        left=max((t for t in by_time if t<center),default=None)
        right=min((t for t in by_time if t>center),default=None)
        if left is None or right is None:
            continue
        earlier=by_time[left]
        later=by_time[right]
        back=(center-left).value/1e9
        forward=(right-center).value/1e9
        left_point,right_point=earlier[0][1],later[0][1]
        left_groups={g for g,_ in earlier}
        right_groups={g for g,_ in later}
        cross=not bool(left_groups&right_groups)
        bearing,_,distance=original.all_ais.GEOD.inv(*left_point[1:3],*right_point[1:3])
        speed=distance/(back+forward)*3600/1852
        for limit,c in audit.items():
            if max(back,forward)>limit:
                continue
            c["within_time_limit"]+=1
            c["within_time_limit_requiring_cross_group_pair"]+=int(cross)
            if not isfinite(speed) or speed>50:
                continue
            c["within_time_and_speed_limit"]+=1
            lon,lat,_=original.all_ais.GEOD.fwd(*left_point[1:3],bearing,distance*back/(back+forward))
            if outline.covers(Point(lon,lat)):
                c["interpolated_inside_footprint"]+=1
                c["inside_requiring_cross_group_pair"]+=int(cross)
    fields=("within_time_limit","within_time_limit_requiring_cross_group_pair","within_time_and_speed_limit",
            "interpolated_inside_footprint","inside_requiring_cross_group_pair")
    return {str(limit):{k:c[k] for k in fields} for limit,c in audit.items()},conflicts


def score(file,time_counts,active):
    fixed,outline,clock,retries=acquisition()
    before=json.loads((PREV/"projected_result.json").read_bytes())
    after=json.loads((PREV/"targeted_result.json").read_bytes())
    if before["acquisition"]!=STEM or after["acquisition"]!=STEM or before["etag"]!=ETAG or after["etag"]!=ETAG:
        raise ValueError("Previous source identity or same acquisition proof differs")
    previous={**before["verified_group_rows"],**after["verified_target_groups"]}
    if any(time_counts[str(i)]["missing_timestamps"] or
           time_counts[str(i)]["rows_decoded"]!=previous[str(i)]["rows_decoded"] or
           time_counts[str(i)]["time_window_rows"]!=previous[str(i)]["time_window_rows"] for i in GROUPS):
        raise ValueError("Current date-time coverage contradicts the previous verified complete counts")
    raw={}
    by_source={}
    complete=all(not time_counts[str(g)]["time_window_rows"] or g in active for g in GROUPS)
    for group in active:
        selector.GROUPS=(group,)
        column_identities=[sparse.Part(group,col,0,1) for col in COLUMNS]
        anonymous,local=selector.select(file,column_identities,outline,clock)
        item=anonymous[str(group)]
        if (item["invalid_time_window_points"] or item["missing_timestamps"] or not item["complete_identity_columns"]
                or item["time_window_rows"]!=time_counts[str(group)]["time_window_rows"]
                or item["expanded_scope_rows"]!=previous[str(group)]["expanded_scope_rows"]
                or item["footprint_rows"]!=previous[str(group)]["footprint_rows"]):
            raise ValueError("Active groups disagree with previous row scope or fail geometric integrity")
        raw[str(group)]=item
        by_source[group]=local
    if not complete:
        raise ValueError("Active group selection excluded part of the registered time interval")
    grouped=defaultdict(list)
    for scoped in by_source.values():
        for token,pings in scoped.items():
            grouped[token].extend(pings)
    roles=original.all_ais.evaluate(grouped,outline,None,None,clock)
    audit,conflicts=audit_brackets(by_source,outline,clock)
    if any(audit[str(l)]["interpolated_inside_footprint"]!=roles["by_role"][f"bracket_{l}s"]["in_footprint"]
           for l in LIMITS) or conflicts!=roles["class_or_duplicate_position_conflicts"]:
        raise ValueError("Independent bracket role verification differs from the original geometry rules")
    tight=roles["distinct_tight_footprint"]
    print("Fully joined all-group anonymous bracket counts", {k:v["in_footprint"] for k,v in roles["by_role"].items()},
          "strict footprint",tight,flush=True)
    return dict(full_bracket_reference_scope=True,source_clock_utc=list(fixed["pvp_utc"]),
                outline_access_retries=retries,geometry_admission="published shared CPHD and GEC footprint",
                previously_modeled_common_water_area_km2=fixed["modeled_water_area_km2"],
                active_group_aggregates=raw,expanded_scope_rows=sum(x["expanded_scope_rows"] for x in raw.values()),
                visible_vessel_station_identities=len(grouped),anonymous_reference_roles=roles,
                independent_geometry_recheck=audit,tight_modeled_water_reference_ceiling=tight,
                eligible_at_footprint_ceiling=tight>=4,
                modeled_water_scored=False,formal_confirmation_scored=False)

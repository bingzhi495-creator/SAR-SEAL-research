"""Current event assignments and raw counts for independent historical peaks and rotation control."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from measure import HERE,DATA,TEACH,DAYS,CACHE,anchors,read,put

def assign(points,refs):
    xyz=np.stack([r[1] for r in refs]);used=set();roles=[];site=[]
    for point,near in zip(points,cKDTree(xyz).query_ball_point(points,r=200.)):
        near=sorted(near,key=lambda j:(np.linalg.norm(point-xyz[j]),j))
        ships=[j for j in near if refs[j][2]=="ship"]
        other=[j for j in near if refs[j][2]=="nonship"]
        free=next((j for j in ships if j not in used),None)
        if free is not None:
            role,j="tp",free;used.add(j)
        elif ships:role,j="duplicate",ships[0]
        elif any(refs[j][2]=="uncertain" for j in near):role,j="ignored",-1
        elif other:role,j="explicit_nonship",other[0]
        else:role,j="unmatched",-1
        roles.append(role);site.append(j)
    return np.array(roles),np.array(site)

def groups(data):
    first,second,distance,rotate=data.T
    ok=np.isfinite(data).all(1)
    assert np.array_equal(ok,np.isfinite(data).any(1))
    p1=first>=8;p2=second>=8;both=p1&p2
    return dict(no_coverage=~ok,neither_bright=ok&~(p1|p2),only_first=p1&~p2,only_second=p2&~p1,
        two_bright_apart=both&(distance>60),two_bright_close=both&(distance<=60),
        rotated_two_bright_close=both&(rotate<=60),both_bright=both,supported=ok)

def summary(v):
    cols=groups(v)
    reps={k:int(val.sum()) for k,val in cols.items()}
    reps["n"]=len(v)
    assert reps["no_coverage"]+reps["neither_bright"]+reps["only_first"]+reps["only_second"]+reps["two_bright_apart"]+reps["two_bright_close"]==len(v)
    return reps

def ledgers(roles,ships):
    counts=Counter(roles)
    return {k:int(counts[k]) for k in ("tp","explicit_nonship","duplicate","unmatched","ignored")}|{"fn":int(ships-counts["tp"])}

def run(day):
    xy,counts,refs,points,old=anchors(day)
    with np.load(CACHE/(day+".npz")) as z:
        assert np.array_equal(counts,z["counts"]) and np.array_equal(xy,z["xy"])
        r,a,grid=np.split(z["values"],np.cumsum(counts)[:2])
    role=np.asarray([v[2] for v in refs])
    roles,site=assign(points,refs)
    baseline=ledgers(roles,np.sum(role=="ship"))
    expected=old["models"]["ordinary"]["locked"]["cal_recall80"]["breakdown"]
    assert all(baseline[k]==expected.get(k,0) for k in baseline if k!="fn")
    out=dict(sea_area_km2=old["area_km2"],all_supported_current_references={c:summary(r[role==c]) for c in ("ship","nonship","uncertain")},
             all_prelocked_reports={c:summary(a[roles==c]) for c in ("tp","explicit_nonship","duplicate","unmatched","ignored")},
             ordinary_lattice=summary(grid),gates={"keep_all":baseline},reference_vs_first_report={})
    state=groups(a)
    for name in ("two_bright_close","rotated_two_bright_close","both_bright"):
        keep=~state[name]
        survived=ledgers(assign(points[keep],refs)[0],np.sum(role=="ship"))
        out["gates"][name]=survived
        assert sum(survived[k] for k in survived if k!="fn")==int(keep.sum())
    for name,ref_class in (("tp","ship"),("explicit_nonship","nonship")):
        # Each known site with a matched alarm appears once, at its best-ranked alarm.
        first={}
        for idx in np.flatnonzero(roles==name):
            j=site[idx];assert role[j]==ref_class
            first.setdefault(j,idx)
        js=list(first);ix=list(first.values())
        rr,aa=r[js],a[ix]
        both=np.isfinite(rr).all(1)&np.isfinite(aa).all(1)
        rc=groups(rr)["two_bright_close"];ac=groups(aa)["two_bright_close"]
        out["reference_vs_first_report"][name]=dict(sites=len(js),both_have_history=int(both.sum()),
            neither=int((both&~rc&~ac).sum()),both_repeat=int((both&rc&ac).sum()),reference_only=int((both&rc&~ac).sum()),report_only=int((both&~rc&ac).sum()))
    return out

def add(records):
    if isinstance(records[0],dict):
        return {k:add([r[k] for r in records]) for k in records[0]}
    return sum(records)

if __name__=="__main__":
    dates={d:run(d) for d in DAYS}
    put(HERE/"results.json",dict(registered_history_only=True,current_model="ordinary",frozen_threshold=read(TEACH/"thresholds.json")["locks"]["ordinary"]["cal_recall80"],
        dates=dates,pooled=add(list(dates.values())),existing_development_dates=True,operational_false_alarms_unverified=True))

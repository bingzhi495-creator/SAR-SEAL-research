"""Registered conditional geometric sensitivity for anonymous Danish 2024-10-26 contacts.

Before receiving the private arrays: inputs are nonnegative seconds a,b around one event, reported
endpoint separation d in metres, and the magnitude of a preexisting along-track static-equivalent
displacement. Model each endpoint error as an independent closed planar disc of radius e. Assume
both station times are exact position-measurement times, instantaneous speed is <= V in the common
Euclidean metric, and headings/acceleration are unconstrained. Freeze V=15,30 m/s and e=0,10,100 m.

The conditional reachable set at the intermediate instant is the intersection of the two discs
R=Va+e, S=Vb+e. Necessity follows by the triangle inequality; for sufficiency choose the closest
point in each endpoint error disc to an intermediate location. Straight legs connect these
two points through that location within the respective travel budgets, with waiting permitted.
Independence here means endpoints are permitted to attain different error vectors, without a
probability model. These choices cannot demonstrate an actual instrument error bound.

Place reports at (0,0) and (d,0) and their linear interpolant at (q,0), q=ad/(a+b). For allowed
x in [max(-R,d-S), min(R,d+S)], squared maximum distance at that x is the smaller of
R^2+q^2-2qx and S^2+q^2-d^2+2(d-q)x. Their slopes bracket zero, so evaluate their intersection
at x=(d^2+R^2-S^2)/(2d), clamped to that interval. The nearest point is on the axis; if q is
outside the interval even zero error at the intermediate time is infeasible. Concentric case
d=0 gives [0,min(R,S)]. An empty intersection is reported explicitly, never as a zero uncertainty.

Freeze QA prior to intake: both circular perimeters sampled independently in polar angle, roots
for feasible arc endpoints polished by a numerical root finder, degeneracies and seeded synthetic
trials, swap symmetry, and all admitted real scalar cases. Primary summary uses the registered
first contact per vessel and secondary uses all contacts. For multiple contacts the worst
conditional radius per vessel is a separate sensitivity. No individual inputs or outputs.
Compare lengths against the old along-track magnitude only, without bearing or cancellation
claims. The assumed endpoint radii and speeds are scenarios; actual uncertainty remains unknown.
"""
import argparse
from hashlib import sha256
import json
from math import cos,hypot,pi,sin,sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
SPEEDS=(15.0,30.0)
ERRORS=(0.0,10.0,100.0)
ANGLE_POINTS=4097
OFFICIAL="https://www.dma.dk/safety-at-sea/navigational-information/ais-data"


def lens(left,right,separation,speed,error):
    if min(left,right,separation,speed,error)<0 or left+right<=0:
        raise ValueError("invalid duration or distance")
    r=left*speed+error
    s=right*speed+error
    d=separation
    if d>r+s:
        return None
    if d==0:
        return 0.,min(r,s)
    q=d*(left/(left+right))
    lo=max(-r,d-s)
    hi=min(r,d+s)
    x=np.clip((d*d+(r-s)*(r+s))/(2*d),lo,hi)
    # Factored circle heights avoid subtracting nearly equal squares at tangency.
    height_sq=max(0.,min((r-x)*(r+x),(s-(x-d))*(s+(x-d))))
    return max(0.,lo-q,q-hi),hypot(x-q,sqrt(height_sq))


def polar_max(left,right,d,speed,error):
    """Independent boundary-angle scan. Resolve short arcs and isolated tangent points."""
    r,s=speed*left+error,speed*right+error
    q=d*left/(left+right)
    tol=3e-12*max(1.,r,s,d)
    if d>r+s:
        return None,None
    angles=np.linspace(0.,pi,ANGLE_POINTS)
    sampled=[];refined=[]
    for cx,radius,other_cx,other_radius in ((0.,r,d,s),(d,s,0.,r)):
        def gap(t):
            return hypot(cx+radius*cos(t)-other_cx,radius*sin(t))-other_radius
        xx=cx+radius*np.cos(angles)
        yy=radius*np.sin(angles)
        feasible=np.hypot(xx-other_cx,yy)<=other_radius+tol
        if feasible.any():
            sampled.append(float(np.max(np.hypot(xx[feasible]-q,yy[feasible]))))
        roots=[]
        f0,f1=gap(0.),gap(pi)
        if f0<=tol: roots.append(0.)
        if f1<=tol: roots.append(pi)
        if f0*f1<0:
            roots.append(brentq(gap,0.,pi,xtol=1e-14))
        for t in roots:
            refined.append(hypot(cx+radius*cos(t)-q,radius*sin(t)))
    if not refined:
        raise AssertionError("feasible circle intersection has no admissible extremum")
    return max(refined),max(sampled) if sampled else None


def numerical_check(cases):
    errors=[];grid_diffs=[];empty=0;exact_grid_empty=0
    for a,b,d,v,e in cases:
        expected=lens(a,b,d,v,e)
        rev=lens(b,a,d,v,e)
        numerical,grid=polar_max(a,b,d,v,e)
        if expected is None:
            assert rev is None and numerical is None
            empty+=1
            continue
        low,high=expected
        assert 0<=low<=high and np.allclose(expected,rev,atol=5e-7,rtol=2e-9)
        discrepancy=abs(high-numerical)
        assert discrepancy<5e-6+2e-8*max(1.,high)
        errors.append(discrepancy)
        if grid is None:
            exact_grid_empty+=1
        else:
            grid_diffs.append(abs(grid-high))
    return dict(total=len(cases),infeasible=empty,feasible_with_no_plain_grid_sample=exact_grid_empty,
                angles_per_semicircle=ANGLE_POINTS,largest_refined_abs_error_m=max(errors,default=None),
                largest_plain_grid_abs_error_m=max(grid_diffs,default=None))


def synthetic():
    # q outside the lens, recent/coincident endpoints, zero leg, unequal radii, internal and external tangency.
    cases=[(1.,9.,190.,15.,20.),(0.,10.,150.,15.,0.),(0.,9.,0.,15.,10.),
           (2.,8.,90.,15.,0.),(5.,5.,150.,15.,0.),(5.,5.,151.,15.,0.),
           (1.,1.,0.,0.,0.),(1.,1.,2.,0.,1.),(1.,1.,2.01,0.,1.),(1.,3.,1e-10,1.,0.)]
    rng=np.random.default_rng(261026)
    for _ in range(400):
        a,b=rng.uniform(.02,45,size=2);v=rng.choice(SPEEDS);e=rng.choice(ERRORS)
        cases.append((a,b,rng.uniform(0.,1.15)*(v*(a+b)+2*e),v,e))
    result=numerical_check(cases)
    assert lens(1.,9.,190.,15.,20.)[0]>0
    return result


def archive_header(path):
    with ZipFile(path) as archive:
        member,=archive.infolist()
        assert member.filename=="aisdk-2024-10-26.csv"
        assert (member.file_size,member.CRC)==(3273752395,0xa288d678)
        with archive.open(member) as stream:
            header=stream.readline(4096)
    cols=header.decode("utf-8-sig").strip().split(",")
    assert len(cols)==26 and cols[0]=="# Timestamp" and "Type of position fixing device" in cols
    return dict(archive_day_utc="2024-10-26",source=OFFICIAL,member_bytes=member.file_size,
                member_recorded_crc32=f"{member.CRC:08x}",header_bytes_sha256=sha256(header).hexdigest(),
                header_columns=len(cols),timestamp_columns=[s for s in cols if "time" in s.lower()],
                position_method_columns=[s for s in cols if "position" in s.lower()],
                row_level_position_error_bound=False,explicit_position_accuracy_flag=False,
                separately_named_receiver_and_transmitter_timestamps=False,per_record_latency=False,
                evidence="Only the original daily CSV header was inspected here. DMA describes a shore-based system carrying ship-reported positions and warns of instrument and reporting error. The exact time and accuracy of the onboard fix cannot be recovered from this header.")


def five(v):
    return [float(a) for a in np.quantile(v,[0,.25,.5,.75,1.])] if len(v) else None


def summarize(rows,old):
    ok=np.isfinite(rows[:,1]);v=rows[ok,1];prior=old[ok]
    return dict(total=len(rows),feasible=int(ok.sum()),infeasible=int((~ok).sum()),
                interpolant_outside_feasible_lens=int((rows[ok,0]>1e-8).sum()),
                conditional_radius_m_min_q25_median_q75_max=five(v),
                along_equivalent_m_min_q25_median_q75_max=five(prior),
                along_equivalent_strictly_larger_than_conditional_radius=int((prior>v+1e-8).sum()),
                equal_within_1e_minus_8_m=int((np.abs(prior-v)<=1e-8).sum()))


def run(source,archive):
    qa=synthetic()
    desc=archive_header(archive)
    with np.load(source,allow_pickle=False) as z:
        assert set(z.files)=={"left_s","right_s","distance_m","along_equivalent_m","vessel_group","first_contact"}
        a,b,d,old,ids,first=(z[k] for k in ("left_s","right_s","distance_m","along_equivalent_m","vessel_group","first_contact"))
    assert np.all(np.isfinite([a,b,d,old])) and np.min([a,b,d,old])>=0
    assert len(a)==16 and np.all(a+b>0) and first.dtype==bool and len(np.unique(ids))==14
    assert len(np.unique(ids[first]))==int(first.sum())==14
    results={};cases=[]
    for v in SPEEDS:
        for e in ERRORS:
            inputs=[(float(x),float(y),float(z),v,e) for x,y,z in zip(a,b,d)]
            cases.extend(inputs)
            rows=np.array([r if r is not None else (np.nan,np.nan) for r in (lens(*m) for m in inputs)])
            maxima=[]
            for k in np.unique(ids):
                values=rows[ids==k,1]
                if np.all(np.isfinite(values)):maxima.append(float(values.max()))
            results[f"V{v:g}_e{e:g}"]=dict(
                first_contact_per_vessel=summarize(rows[first],old[first]),all_contacts=summarize(rows,old),
                worst_per_vessel_all_contacts_feasible=dict(vessels=len(maxima),total_vessels=len(np.unique(ids)),
                           conditional_radius_m_min_q25_median_q75_max=five(maxima)))
    info=dict(formulas_and_registration="See bounds.py module documentation. Distances in the supplied local Euclidean metric.",
              header_check=desc,primary="First contact per vessel. The old absolute along-track proxy is a scale comparator only.",
              scenarios=results,synthetic_independent_angular_qa=qa,
              event_scenarios_independent_angular_qa=numerical_check(cases),true_error_upper_bound_m=None,
              uncertainty="No unconditional speed bound, independent position error bound, or separate fix/transmission/receipt clocks. No radar position truth or inclination to infer the direction of error.")
    (HERE/"bounds.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description="Conditional two-endpoint planar bounds")
    p.add_argument("contacts",type=Path);p.add_argument("archive",type=Path)
    args=p.parse_args();run(args.contacts,args.archive)

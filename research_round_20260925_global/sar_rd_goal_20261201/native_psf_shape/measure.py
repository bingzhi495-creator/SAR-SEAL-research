"""Point-hypothesis response using real Sentinel-1 metadata and an ideal scatterer."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200824", "20200910")
WIDTHS = (64, 128, 256)
PHASES = ((0,0), (10,0), (0,10), (10,10))
AXIS_GRID = np.arange(-260,261,dtype=float)
SIDE = 80
POS = np.arange(-SIDE,SIDE+1,20)
CLOUD = np.stack(np.meshgrid(POS,POS),axis=-1).reshape(-1,2)
BETA = (.5,1.0)


def read(path):
    return json.loads(path.read_bytes())


def setup(project):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    sys.path.insert(0,str(PUBLIC/"west_complete_rd_fallback"))
    from extract_native import choose_native_crops, physical_locations, radar
    return choose_native_crops, physical_locations, radar


def ground_jacobian(geo,forward,row,col):
    r = np.array([row-.5,row+.5,row,row])
    c = np.array([col,col,col-.5,col+.5])
    lat,lon=geo.geo(r,c)
    ground=np.column_stack(forward.transform(lon,lat))
    return np.stack([ground[1]-ground[0],ground[3]-ground[2]],axis=1)


def phi(prm,t,row,col):
    geo,prf,_,_,rates,first=prm
    rate=np.interp(col,np.arange(len(rates)),rates)
    dt=first+t/prf-(geo.burst_row+row)*geo.line_interval
    return .5*rate*dt**2


def hann_half_frequency(width):
    taper=np.hanning(width)
    center_time=np.arange(width)-(width-1)/2
    return brentq(lambda f: (np.cos(2*np.pi*f*center_time)@taper/taper.sum())**2-.5,
                  0, 1.5/width)

def half_width(response,grid=AXIS_GRID):
    m=len(grid)//2
    assert np.isclose(response[m],1.,atol=1e-10)
    left=np.flatnonzero(response[:m]<.5)
    right=np.flatnonzero(response[m+1:]<.5)
    if not len(left) or not len(right):
        return None
    a,b=left[-1],right[0]+m+1
    wl=np.interp(.5,response[a:a+2],grid[a:a+2])
    wr=np.interp(.5,response[b-1:b+1][::-1],grid[b-1:b+1][::-1])
    return float(wr-wl)


def model_grid(phase_coordinates,prm,j,row,col,pulse,width,counter):
    t=pulse+np.arange(-width//2,width//2)
    r,c=(np.linalg.inv(j)@CLOUD.T)+np.array([[row],[col]])
    assert np.all(np.abs(j@np.linalg.inv(j)-np.eye(2))<1e-12)
    q=phi(prm,t,r[:,None],c[:,None])
    h=np.exp(-2j*np.pi*q)
    expected_range,_,_=phase_coordinates(prm,t,r[:,None],c[:,None])
    ideal_bin=np.floor(expected_range)
    frac=expected_range-ideal_bin
    taper=np.hanning(width)
    taper/=taper.sum()
    result={}
    for de,dn in PHASES:
        dr,dc=np.linalg.solve(j,[de,dn])
        source_row,source_col=row+dr,col+dc
        source_range,_,_=phase_coordinates(prm,t,source_row,source_col)
        phase=np.exp(2j*np.pi*phi(prm,t,source_row,source_col))
        d=ideal_bin-source_range
        for beta in BETA:
            amplitude=(1-frac)*np.sinc(beta*d)+frac*np.sinc(beta*(d+1))
            value=abs(np.sum(amplitude*h*(phase*taper),axis=1))**2
            maxval=value.max()
            counter["numerical_models"]+=1
            assert 0<maxval<=1.+1e-10
            # Validate one independent direct complex summation without changing the model.
            if counter["numerical_models"]%117==1:
                active=int(np.argmax(value))
                exact=sum(complex(a)*complex(b)*complex(c)*float(w)
                          for a,b,c,w in zip(amplitude[active],h[active],phase,taper))
                np.testing.assert_allclose(maxval,abs(exact)**2,atol=2e-13,rtol=0)
                counter["independent_scalar_checks"]+=1
            result[(de,dn,beta)]=shape(value,j[:,0])
    return result


def shape(values,direction):
    maxv=values.max()
    take=values>=maxv*.5
    coords=CLOUD[take]
    values=values[take]
    likely_boundary=bool((abs(coords)==SIDE).any())
    weights=values/values.sum()
    x=coords-np.sum(coords*weights[:,None],axis=0)
    matrix=x.T@(x*weights[:,None])
    eig,vectors=np.linalg.eigh(matrix)
    num=int(len(coords))
    if eig[1]-eig[0] <= 1e-9:
        return num,likely_boundary,None,None
    unit=direction/np.linalg.norm(direction)
    angle=np.rad2deg(np.arccos(np.minimum(abs(vectors[:,-1]@unit),1.)))
    ratio=(max(0.,eig[0])/eig[1])**.5
    return num,likely_boundary,float(angle),float(ratio)


def rq(values):
    if not len(values):
        return None
    return [float(v) for v in np.round(np.quantile(values,[.1,.5,.9]),3)]


def reduce_shapes(rows):
    valid=[(a,r) for _,_,a,r in rows if a is not None]
    ar=np.array(valid).reshape(-1,2)
    return dict(models=len(rows),median_core_cells=float(np.median([r[0] for r in rows])),
                at_grid_edge=sum(r[1] for r in rows),no_axis=sum(r[2] is None for r in rows),
                minor_to_major_p10_p50_p90=rq(ar[:,1]),
                native_azimuth_angle_deg_p10_p50_p90=rq(ar[:,0]),
                within_15deg=int((ar[:,0]<=15).sum()))


def day(data,scanned,choose_native_crops,physical_locations,radar):
    src=data/"west_echo_only_route"/f"{scanned}_echo.npz"
    cut=read(PUBLIC/"west_echo_only_route"/"results.json")["center_route_cut"]
    with np.load(src,allow_pickle=False) as z:
        echoes=z["full"]
    sites=echoes[echoes[:,0]>=cut,1:].astype(int)
    files,inventory=radar.raw_paths(scanned)
    _,_,_,forward=physical_locations(scanned,sites)
    selected,geometry=choose_native_crops(scanned,sites,files)
    counter=Counter()
    shape_rows={w:{str(b):[] for b in BETA} for w in (64,256)}
    fullwidth={w:[] for w in WIDTHS}
    half_jitter={w:[] for w in WIDTHS}
    one_cell={w:[] for w in WIDTHS}
    native_spacing=[]
    pulse_span={w:[] for w in WIDTHS}
    closed_frequency={w:hann_half_frequency(w) for w in WIDTHS}
    max_width_error=0.
    for i,(key,where,width,*_) in sorted(selected.items()):
        if width!=256:    # Same anchor set can use all widths.
            continue
        pulse,row,col=where
        prm=geometry[key][1]  # VH phase coefficients.
        j=ground_jacobian(prm[0],forward,row,col)
        projected=float(np.linalg.norm(j[:,0]))
        native_spacing.append([projected,float(np.linalg.norm(j[:,1]))])
        counter["anchors"]+=1
        for aperture in WIDTHS:
            t=pulse+np.arange(-aperture//2,aperture//2)
            taper=np.hanning(aperture)
            ds=AXIS_GRID/projected
            q=phi(prm,t,row+ds[:,None],col)
            s=phi(prm,t,row,col)
            delta=s-q
            centered=np.sum(np.exp(2j*np.pi*delta)*taper,axis=1)/taper.sum()
            value=abs(centered)**2
            width_m=half_width(value)
            if width_m is not None:
                fullwidth[aperture].append(width_m)
                rate=abs(np.interp(col,np.arange(len(prm[4])),prm[4]))
                exact=2*closed_frequency[aperture]*prm[1]/(rate*prm[0].line_interval)*projected
                gap=abs(width_m-exact)
                assert gap<.04
                max_width_error=max(max_width_error,gap)
            one_cell[aperture].append(float(value[len(AXIS_GRID)//2+20]))
            pulse_span[aperture].append(aperture/prm[1])
            if i%11==0:
                # Integer half-pulse center error is simulated as a continuous half sample
                # applied to the same observation and hypotheses before quantizing the grid.
                jj=t+.5
                x=abs(np.sum(np.exp(2j*np.pi*(phi(prm,jj,row,col)-phi(prm,jj,row+ds[:,None],col)))*taper,
                             axis=1)/taper.sum())**2
                changed=half_width(x)
                if width_m is not None and changed is not None:
                    half_jitter[aperture].append(abs(changed-width_m))
        for aperture in shape_rows:
            result=model_grid(radar.phase_coordinates,prm,j,row,col,pulse,aperture,counter)
            for (_,_,beta),numbers in result.items():
                shape_rows[aperture][str(beta)].append(numbers)
    return dict(anchors=len(sites),center_measured_256=counter["anchors"],
                native_ground_spacing_m={"azimuth":rq(np.array(native_spacing)[:,0]),
                                         "range":rq(np.array(native_spacing)[:,1])},
                widths={str(w):dict(fwhm_sites=len(fullwidth[w]),
                                    axis_fwhm_m=rq(fullwidth[w]),
                                    axis_power_after_20m=rq(one_cell[w]),
                                    pulse_duration_s=rq(pulse_span[w]),
                                    half_pulse_jitter_sites=len(half_jitter[w]),
                                    half_pulse_fwhm_change_m=rq(half_jitter[w])) for w in WIDTHS},
                morphology={str(w):{k:reduce_shapes(v) for k,v in s.items()} for w,s in shape_rows.items()},
                arithmetic_checks=counter,largest_fwhm_error_vs_continuous_hann_m=max_width_error)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    args=p.parse_args()
    ops=setup(args.project)
    report={d:day(args.data,d,*ops) for d in DAYS}
    assert sum(v["anchors"] for v in report.values())==624
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for d,row in report.items():
        print(d,row["center_measured_256"],row["widths"],row["morphology"],flush=True)

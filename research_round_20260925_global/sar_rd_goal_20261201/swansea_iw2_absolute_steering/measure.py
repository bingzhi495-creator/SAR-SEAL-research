"""Audit Swansea electronic steering references without fitting to echo power."""
from hashlib import sha256
import json

import erfa
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sources import API, GEO, HERE, SOURCE, TARGET_ROWS, collect, load_previous

BODY = np.array([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,-1.]])
OFFSETS = (-5.,0.,5.)
ANGLES = (-.05,0.,.05)
MID_CODE = 511.5


def numbers(a):
    return np.array([np.min(a),np.median(a),np.max(a)]).astype(float).tolist()


def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def earth(t, final_rows):
    frac = (18*3600+6*60+t)/86400
    day = np.full_like(frac,2459186.5)
    xp,yp,ut,dx,dy = (row0+(row1-row0)*frac for row0,row1 in zip(*final_rows.values(),strict=True))
    arc = np.deg2rad(1/3600)
    uta,utb = erfa.utcut1(day,frac,ut)
    taa,tab = erfa.utctai(day,frac)
    tta,ttb = erfa.taitt(taa,tab)
    x,y,s = erfa.xys06a(tta,ttb)
    c = erfa.c2ixys(x+dx*arc/1000,y+dy*arc/1000,s)
    p = erfa.pom00(xp*arc,yp*arc,erfa.sp00(tta,ttb))
    j = erfa.bp06(2451545.,0.)[0]
    return erfa.c2tcio(c,erfa.era00(uta,utb),p) @ j.T


def angular(a,b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))


def frames(orbit, times, info, eop):
    at,q = info
    nominal = Slerp(at,Rotation.from_quat(q))
    alternative = Slerp(at,Rotation.from_quat(q[:,[1,2,3,0]]))
    at_e = earth(times,eop)
    correct = nominal(times).as_matrix()
    wrong = alternative(times).as_matrix()
    translation = orbit(times)
    up = unit(translation)
    v = orbit(times,1)
    along = unit(v-np.sum(v*up,axis=-1,keepdims=True)*up)
    right = unit(np.cross(-up,along))
    variants = {}
    for name,r in (("registered_q3_body",correct@BODY),("q3_unpermuted",correct),
                   ("q0_unpermuted",wrong),("q0_inverse_unpermuted",np.swapaxes(wrong,-1,-2))):
        fixed = at_e@r
        track_delta = angular(fixed[:,:,0],along)
        down_delta = angular(fixed[:,:,2],-up)
        side_dot = np.sum(fixed[:,:,2]*right,axis=-1)
        valid = (track_delta<5)&(down_delta>=20)&(down_delta<=45)&(side_dot>0)
        variants[name] = dict(track_angle_deg=numbers(track_delta), off_nadir_deg=numbers(down_delta),
                              right_dot=numbers(side_dot),cc_count=int(valid.sum()))
    return (lambda t:(earth(t,eop)@nominal(t).as_matrix()@BODY)[:,:,0]),variants


def bracketed_axes(body_x, tx):
    # Interpolate the rotating body axis across the ~5.9–6.0 ms return interval.
    a0,a1 = body_x(tx+.004),body_x(tx+.008)
    centre = body_x(tx+.006)
    interpolation_error = float(np.max(abs(centre-unit((a0+a1)/2))))
    if interpolation_error > 1e-7:
        raise ValueError("Receiving body-axis interpolation failed independent midpoint check")
    return body_x(tx),a0,a1,interpolation_error


def arrival(orbit, xyz, tx, axes):
    distance,_ = GEO.two_way(orbit,xyz,tx)
    dt = 2*distance/GEO.C
    if np.min(dt)<.004 or np.max(dt)>.008:
        raise ValueError("Computed echo arrives outside independent attitude bracket")
    ty = tx+dt
    send,recv = unit(xyz[...,None,:]-orbit(tx)),unit(xyz[...,None,:]-orbit(ty))
    a_b,a0,a1,_ = axes
    receive_axis = unit(a0+(dt[...,None]-.004)/.004*(a1-a0))
    az_tx = np.rad2deg(np.arcsin(np.clip(np.sum(send*a_b,axis=-1),-1,1)))
    az_rx = np.rad2deg(np.arcsin(np.clip(np.sum(recv*receive_axis,axis=-1),-1,1)))
    return np.minimum(az_tx,az_rx),np.maximum(az_tx,az_rx)


def read_command(t,codes,rate):
    ts = t-t.mean()
    slope, code0 = np.polyfit(ts,codes,1)
    if slope<=0 or set(np.diff(codes))!={0,1}:
        raise ValueError("All valid consecutive code addresses must follow the preregistered monotone model")
    code_epoch = t.mean()+(MID_CODE-code0)/slope
    measured = rate*(codes[TARGET_ROWS]-MID_CODE)/slope
    record = dict(packets=len(t),first_last_utc=[SOURCE.iso(t[0]),SOURCE.iso(t[-1])],
                  exact_first_last_addresses=[int(codes[0]),int(codes[-1])],
                  uniform_fit_degrees_per_address=float(rate/slope), uniform_fit_addresses_per_second=float(slope),
                  whole_fit_max_residual_address=float(np.max(abs(codes-(slope*ts+code0)))),
                  assumed_electrical_zero_address=MID_CODE,our_mid_code_epoch_utc=SOURCE.iso(code_epoch),
                  first_last_selected_code_degrees=measured[[0,-1]].tolist(),
                  true_angular_lookup_provided=False)
    return measured,code_epoch,record


def geometry_doppler(orbit, grd, source, body_x, t, xyz):
    q0 = min(grd.findall(".//dcEstimate"),key=lambda n:abs(SOURCE.sec(n.findtext("azimuthTime"))-t))
    dqt = SOURCE.sec(q0.findtext("azimuthTime"))
    tt = np.array([dqt])
    x = body_x(tt)[0]
    v = orbit(dqt,1)
    p = orbit(dqt)
    rays = unit(xyz-p)
    broadside = unit(rays - (rays@x)[:,None]*x)
    beam_freq = 2*source["carrier"]/GEO.C * (broadside @ v)
    tau = 2*np.linalg.norm(xyz-p,axis=1)/GEO.C
    base = tau - float(q0.findtext("t0"))
    coeff = lambda tag: np.fromstring(q0.findtext(tag),sep=" ")
    expected = np.polynomial.polynomial.polyval(base,coeff("geometryDcPolynomial"))
    estimated = np.polynomial.polynomial.polyval(base,coeff("dataDcPolynomial"))
    return dict(production_record_utc=SOURCE.iso(dqt),actual_scope="250 m chart-wet/range/phase cell-center rays",
                predicted_mechanical_broadside_hz=numbers(beam_freq),product_geometry_hz=numbers(expected),
                product_data_derived_hz=numbers(estimated),mechanical_minus_product_geometry_hz=numbers(beam_freq-expected))


def read_grid(rows):
    return np.array([(i,j) for j,runs in rows for lo,hi in runs for i in range(lo,hi)])


def grid(use,scale,runtime,variants,passes,geoid):
    pcs = use*scale
    lx = pcs[:,0,None]+np.array([0,0,scale,scale])
    ly = pcs[:,1,None]+np.array([0,scale,0,scale])
    lon,lat = GEO.inverse(lx,ly)
    z = API["undulation"](geoid,lon,lat)
    orbit = runtime["source"]["orbit"]
    n = len(use)
    summaries = {key: {} for key in variants}
    for key in summaries:
        for d in passes:
            summaries[key][d] = {"nominal":0,"shared_margin":0}
    relative = {key:[np.inf,-np.inf] for key in variants}
    checks = [np.inf,-np.inf]
    for ix in np.array_split(np.arange(n),(n+159)//160):
        minima = {name:np.full(len(ix),np.inf) for name in variants}
        maxima = {name:np.full(len(ix),-np.inf) for name in variants}
        for sea in OFFSETS:
            target = GEO.xyz(lon[ix],lat[ix],z[ix]+sea)
            for tx,baxes in zip(runtime["clocks"],runtime["axes"],strict=True):
                low,high = arrival(orbit,target,tx,baxes)
                distance,orb_az = GEO.two_way(orbit,target,tx)
                checks[0] = min(checks[0],float(np.min(distance)))
                checks[1] = max(checks[1],float(np.max(distance)))
                for name,(command,frame) in variants.items():
                    lo,hi = (low,high) if frame=="body" else (orb_az,orb_az)
                    minima[name] = np.minimum(minima[name],(lo-command).min(axis=(1,2)))
                    maxima[name] = np.maximum(maxima[name],(hi-command).max(axis=(1,2)))
        for name in summaries:
            lo,hi = minima[name],maxima[name]
            relative[name][0] = min(relative[name][0],float(lo.min()))
            relative[name][1] = max(relative[name][1],float(hi.max()))
            for level,(a,b) in passes.items():
                summaries[name][level]["nominal"] += int(np.count_nonzero((lo>=a)&(hi<=b)))
                common = np.ones(len(lo),dtype=bool)
                for off in ANGLES:
                    common &= (lo-off>=a)&(hi-off<=b)
                summaries[name][level]["shared_margin"] += int(np.count_nonzero(common))
    area = {key:{d:{kind:{"n":v,"km2":v*scale**2/1e6} for kind,v in result.items()}
                 for d,result in cases.items()} for key,cases in summaries.items()}
    return dict(grid_m=scale,chart_range_phase_cells=n,source_prelocked_slant_support_m=checks,
                relative_look_minus_command_minmax_deg=relative,modeled_azimuth_gain_areas=area)


def main():
    (h,t,c,pr), (eop,ee), (cat,cc), (source,rate,passes,t_att,q,info,src), (tile,geoid) = collect()
    old_grid,g_hash = load_previous("raster.json")
    old_measure,m_hash = load_previous("summary.json")
    if abs(t[0]-cat["asf_raw_sensing_clock"])>1.6e-5 or [SOURCE.iso(q) for q in t[TARGET_ROWS][[0,-1]]]!=old_measure["measured_start_stop_utc"]:
        raise ValueError("Official and previous exact measured times did not verify")
    command,tref,relative = read_command(t,c,rate)
    htime = t[TARGET_ROWS]
    centre_win = float(0.5*(t[0]+t[-1]))
    slc0,slc_mid = cat["asf_focused_clock"]
    body_x,control = frames(source["orbit"],htime,(t_att,q),eop)
    true = htime-h["rank"]*h["pri"]
    clocks = (true,true-h["swst"])
    axes = [bracketed_axes(body_x,t_) for t_ in clocks]
    variants = {
        "attitude_command_affine":(command,"body"),
        "attitude_command_reverse":(-command,"body"),
        "attitude_wrong_focus_first":(rate*(htime-slc0),"body"),
        "attitude_focused_midpoint":(rate*(htime-slc_mid),"body"),
        "attitude_native_midpoint":(rate*(htime-centre_win),"body"),
        "previous_velocity_native_midpoint":(rate*(htime-centre_win),"orbit"),
    }
    out = {}
    runtime = dict(source=source,clocks=clocks,axes=axes)
    for scale in (250,500):
        use = read_grid(old_grid["scales"][str(scale)]["range_phase"])
        out[scale] = grid(use,scale,runtime,variants,passes,tile)
        print("Grid complete",scale,out[scale]["chart_range_phase_cells"],flush=True)
    us = read_grid(old_grid["scales"]["250"]["range_phase"])*250+125
    lon,lat = GEO.inverse(*us.T)
    dop = geometry_doppler(source["orbit"],source["grd"],source,body_x,np.mean(htime),
                           GEO.xyz(lon,lat,API["undulation"](tile,lon,lat)))
    receipt = [pr,ee]+cc+src+geoid
    rec = dict(state="official_downlink_attitude_and_complete_command_clock_steering_hypotheses",
               sources=receipt,total_public_input_bytes=sum(v["bytes"] for v in receipt),native_echo_read_bytes=0,
               previous_measurement_summary_sha256=m_hash,previous_range_phase_raster_sha256=g_hash,
               protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
               established_catalogue_binding=cat,observed_pulse_commands=relative,
               raw_stored_centre_utc=SOURCE.iso(centre_win),
               command_zero_minus_focus_centre_ms=float((tref-slc_mid)*1000),
               command_zero_minus_raw_centre_ms=float((tref-centre_win)*1000),
               exact_native_window_utc=[SOURCE.iso(htime[0]),SOURCE.iso(htime[-1])],
               downlink_metadata=info,attitude_control_case_checks=control,
               attitude_bracketing_utc=[SOURCE.iso(x) for x in t_att[np.searchsorted(t_att,np.mean(htime))+np.array([-1,0])]],
               max_axis_interpolation_component_error=max(x[3] for x in axes),
               production_geometry_doppler_check=dop,three_height_offsets_m=OFFSETS,
               coverage=out,absolute_electronic_boresight_verified=False,
               complete_external_truth=False,actual_population_metrics=None)
    (HERE/"audit.json").write_text(json.dumps(rec,indent=2,allow_nan=False,sort_keys=True)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

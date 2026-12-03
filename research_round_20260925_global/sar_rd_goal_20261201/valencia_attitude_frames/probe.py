"""Check Valencia L1 reported Euler angles and a fixed mechanical-axis hypothesis."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import erfa
import numpy as np
import requests
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"valencia_grd_static_alignment"))
import align_static as previous
from bounded_cog import BoundedCog

NAV = ROOT/"valencia_downlink_attitude"/"probe.py"
spec = importlib.util.spec_from_file_location("attitude_intake", NAV)
attitude = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attitude)

EOP_URL = "https://maia.usno.navy.mil/ser7/finals2000A.all"
EOP_SPAN = (3593620, 3594747)
EOP_MJD = (60800, 60801)
ANGLE_FIELDS = ("roll", "pitch", "yaw")
MECHANICAL_COLUMNS = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
OMEGA = np.array([0., 0., 7.29211585e-5])
EARTH_ANGLE = np.deg2rad(1./3600.)
# This angle is a deliberately broad mechanical sanity gate, not electronic beam support.
X_VELOCITY_SANITY_LIMIT_DEG = 5.
Z_RIGHT_SANITY_INTERVAL_DEG = (20., 45.)


def data(folder, name):
    return json.loads((ROOT/folder/name).read_bytes())


def ranges():
    start, last = EOP_SPAN
    req = {"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"}
    with requests.Session() as session:
        session.auth = lambda req:req
        with session.get(EOP_URL, headers=req, timeout=(6,10), stream=True, allow_redirects=False) as r:
            if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{last}/"):
                raise ValueError("Expected an exact USNO IERS Bulletin A/B range")
            raw = r.raw.read(last-start+1)
    if len(raw) != last-start+1:
        raise ValueError("EOP range was truncated")
    rows = {}
    for line in raw.splitlines():
        mjd = int(float(line[7:15]))
        if mjd in EOP_MJD:
            if len(line) != 187:
                raise ValueError("Unexpected EOP column widths")
            rows[mjd] = [float(line[a:b]) for a,b in ((134,144),(144,154),(154,165),(165,175),(175,185))]
    if list(rows) != list(EOP_MJD):
        raise ValueError("Missing final Bulletin B observations on requested UTC days")
    return rows, dict(url=EOP_URL, http_status=206, exact_source_bytes=len(raw), span=list(EOP_SPAN),
                      sha256=sha256(raw).hexdigest(), bulletin_B_rows=rows)


def annotation():
    body, etag = attitude.exact_prefix()
    state, ts, timestamps, q, angles = attitude.read_attitude(body, etag)
    if state["attitude_rows"] != 25:
        raise ValueError("Unexpected current official attitude source")
    return state, ts, timestamps, q, angles


def earth_transform(t, b):
    t = np.asarray(t)
    u = 60800. + (18*3600+60+52+t)/86400.
    # Interpolate Bulletin B xp, yp, UT1-UTC, dX, dY at UTC days.
    xp, yp, dut, dx, dy = [np.interp(u, EOP_MJD, field) for field in np.array(list(b.values())).T]
    day_frac = (18*3600+60+52+t)/86400.
    day = np.broadcast_to(2460800.5, day_frac.shape)
    ut_a, ut_b = erfa.utcut1(day, day_frac, dut)
    ta_a, ta_b = erfa.utctai(day, day_frac)
    tt_a, tt_b = erfa.taitt(ta_a, ta_b)
    x, y, s = erfa.xys06a(tt_a, tt_b)
    celestial = erfa.c2ixys(x+dx*EARTH_ANGLE/1000., y+dy*EARTH_ANGLE/1000., s)
    polar = erfa.pom00(xp*EARTH_ANGLE, yp*EARTH_ANGLE, erfa.sp00(tt_a, tt_b))
    gcrs_to_itrf = erfa.c2tcio(celestial, erfa.era00(ut_a, ut_b), polar)
    j2000_bias = erfa.bp06(2451545., 0.)[0]
    itrf_to_j2000 = j2000_bias @ np.swapaxes(gcrs_to_itrf,-1,-2)
    gcrs_to_tod = erfa.pnm06a(tt_a, tt_b)
    j2000_to_tod = gcrs_to_tod @ j2000_bias.T
    return itrf_to_j2000, j2000_to_tod


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def angle(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a*b,axis=-1),-1.,1.)))


def numbers(a):
    return [float(np.min(a)),float(np.median(a)),float(np.max(a))]


def apply(m,x):
    return np.einsum("...ij,...j->...i",m,x)


def local(orbit,t,eop):
    itrf_to_j, j_to_tod = earth_transform(t,eop)
    p, v = orbit(t), orbit(t,1)
    off = .05
    g = lambda d: apply(earth_transform(t+d,eop)[0],orbit(t+d))
    p_i = apply(itrf_to_j,p)
    v_i = (g(off)-g(-off))/(2.*off)
    p_tod=apply(j_to_tod,p_i)
    v_tod=apply(j_to_tod,v_i)
    p_tod[:,2]*=1+.0060611
    rel=v_tod-np.cross(OMEGA,apply(j_to_tod,p_i))
    asgard_l=unit(np.cross(p_tod,rel))
    asgard_b=-unit(rel)
    asgard_u=unit(np.cross(asgard_l,asgard_b))
    asgard_zd_in_j = np.swapaxes(j_to_tod,-1,-2) @ np.stack((asgard_l,asgard_b,asgard_u),axis=-1)
    up = unit(p)
    v_track = unit(v-np.sum(v*up,axis=-1,keepdims=True)*up)
    right = unit(np.cross(-up,v_track))
    return itrf_to_j, up, v_track, right, asgard_zd_in_j, unit(v_i)


def xml_euler_check(q, angles):
    euler = Rotation.from_quat(q*np.array([-1.,-1.,1.,1.])).as_euler("YXZ",degrees=True)[:,[1,0,2]]
    error=(euler-angles+180.)%360.-180.
    return dict(published_fields=list(ANGLE_FIELDS), quaternion_vector_scalar_map=["-q0","-q1","q2","q3"],
                scipy_intrinsic_quaternion_to_euler_order="YXZ",
                xml_roll_pitch_yaw_output_permutation=[1,0,2],
                max_axis_absolute_error_deg=np.max(abs(error),axis=0).tolist(),
                max_absolute_error_deg=float(np.max(abs(error))),
                rms_all_errors_deg=float(np.sqrt(np.mean(error**2))))


def physical_frame(orbit,t,q,eop):
    to_j, up, forward, right, asgard_zd, inertial_forward = local(orbit,t,eop)
    to_earth = np.swapaxes(to_j,-1,-2)
    raw_q3 = Rotation.from_quat(q).as_matrix()
    raw_q0 = Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    cases = {"direct_q0_scalar":raw_q0,
             "inverse_q0_scalar":np.swapaxes(raw_q0,-1,-2),
             "direct_q3_scalar":raw_q3,
             "asgard_axes_geometric_candidate_q3_scalar":raw_q3@MECHANICAL_COLUMNS}
    observations = {}
    for k, r in cases.items():
        ef = to_earth@r
        read_x = angle(ef[:,:,0],forward)
        read_z = angle(ef[:,:,2],-up)
        projection = np.sum(ef[:,:,2]*right,axis=1)
        observations[k]=dict(nominal_x_vs_earth_relative_velocity_deg_min_p50_max=numbers(read_x),
                             nominal_x_vs_inertial_track_deg_min_p50_max=numbers(angle(r[:,:,0],inertial_forward)),
                             nominal_z_off_nadir_deg_min_p50_max=numbers(read_z),
                             nominal_z_right_dot_min_p50_max=numbers(projection),
                             samples_passing_coarse_mechanical_geometry=int(((read_x<X_VELOCITY_SANITY_LIMIT_DEG)
                                &(read_z>=Z_RIGHT_SANITY_INTERVAL_DEG[0])
                                &(read_z<=Z_RIGHT_SANITY_INTERVAL_DEG[1])&(projection>0.)).sum()))
    old_phi=(280.46061837+360.98564736629*((60800.+2400000.5-2451545.)+(18*3600+60+52+t)/86400.))%360
    approximation = Rotation.from_euler('z', old_phi,degrees=True)
    eop_vs_coarse = (Rotation.from_matrix(to_j)*approximation.inv()).magnitude()
    eo_rpy=(Rotation.from_matrix(raw_q3).inv()*Rotation.from_matrix(asgard_zd)).as_euler("YXZ",degrees=True)
    eo_rpy[:,2]*=-1
    return dict(mechanical_axes_in_grd_coordinate_convention=["-Y","-X","-Z"],
                mechanics_check_X_deg_upper=X_VELOCITY_SANITY_LIMIT_DEG,
                mechanics_check_Z_deg_interval=list(Z_RIGHT_SANITY_INTERVAL_DEG),
                mechanics_check_requires_right_look=True,
                records_checked=len(t), alternate_frame_cases=observations,
                full_EOP_vs_previous_GMST_only_rotation_deg_min_p50_max=numbers(np.rad2deg(eop_vs_coarse)),
                asgard_zero_doppler_to_attitude_roll_pitch_yaw_deg_min_p50_max=[numbers(a) for a in eo_rpy.T])


def ground(orbit,times,q,eop,cog,shapes):
    pri=data("valencia_rd_footprint","footprint.json")["groups"]["8"]["pri_s"]
    rate=data("valencia_rd_footprint","ancillary.json")["azimuth_steering_rate_degrees_per_second"]
    old=data("valencia_port_target_window","target_window.json")
    new=data("valencia_grd_second_locality","geometry_lock.json")
    lookups={"y3":(47,new,new["selected_utc"]),"y4":(73,old,old["selected_source_utc"])}
    to_pixel, _=previous.projection(cog)
    pts=np.array([x.representative_point().coords[0] for x in shapes])
    xy=to_pixel(pts)
    in_domain=np.isfinite(xy).all(axis=1)
    pts=pts[in_domain]
    xyz=previous.geo.ground_xyz(pts)
    xy=np.rint(xy[in_domain]).astype(int)
    tile=cog.tiles_for(xy[:,1],xy[:,0])
    outcomes={}
    for key,(tile_id, prior, t) in lookups.items():
        ts=np.array([attitude.seconds(x) for x in t])
        ts=np.r_[ts[0], np.mean(ts),ts[1]]
        to_j, up, forward, right, _, _=local(orbit,ts,eop)
        mechanics=np.swapaxes(to_j,-1,-2)@q(ts).as_matrix()@MECHANICAL_COLUMNS
        position=orbit(ts)
        actual=unit(xyz[tile==tile_id,None,:]-position)
        # Reflect across the local nadir/along-track plane, preserving range and elevation magnitude.
        wrong=actual-2.*np.einsum("cpi,pi->cp",actual,right)[:,:,None]*right
        x_mech=mechanics[:,:,0]
        z_mech=mechanics[:,:,2]
        nominal_view_xyz=unit(orbit(ts,1))
        nominal = present(actual, nominal_view_xyz)
        mechanical = present(actual,x_mech)
        commands=prior["selected_actual_beam_code_start_end"]
        full=prior["longest_interval_beam_codes"]
        count=prior["longest_increasing_command_interval"]
        code_rate=(full[1]-full[0])/((count[1]-count[0])*pri)
        prior_steer=rate*((np.mean(commands)-np.mean(full))/code_rate + ts-ts.mean())
        # Preserve the earlier geometric admission policy when comparing angles.
        lag=prior["lag_bounds_predeclared"]
        fp=data("valencia_rd_footprint","footprint.json")["groups"]["8"]
        dist=np.linalg.norm(xyz[tile==tile_id,None,:]-position,axis=2)
        first=fp["slant_origin_before_instrument_adjustments_m"]+lag[0]*fp["sample_spacing_m"]+1000.
        last=fp["slant_origin_before_instrument_adjustments_m"]+lag[1]*fp["sample_spacing_m"]-1000.
        locked=np.all(abs(nominal-prior_steer)<=.065,axis=1) & np.all((dist>=first)&(dist<=last),axis=1)
        look=angle(actual[locked],z_mech)
        null=angle(wrong[locked],z_mech)
        if not locked.any():
            raise ValueError("The earlier physical query supplied no eligible published static anchors")
        outcomes[key]=dict(tile=tile_id, static_chart_geometry_only_count=int(locked.sum()),
                           relative_to_candidate_mechanical_plus_Z_deg_min_p50_max=numbers(look),
                           reflected_left_null_deg_min_p50_max=numbers(null),
                           left_minus_right_absolute_Z_angle_deg_min_p50_max=numbers(null-look),
                           geometry_azimuth_shift_vs_prior_degree_min_p50_max=numbers(mechanical[locked]-nominal[locked]),
                           earlier_predicted_azimuth_center_deg_at_mid=float(prior_steer[1]),
                           using_earlier_nominal_command_center_on_new_axes_residual_deg_min_p50_max=numbers(mechanical[locked]-prior_steer))
    return outcomes


def present(a,b):
    return np.rad2deg(np.arcsin(np.clip(np.einsum("cpi,pi->cp",a,b),-1.,1.)))


def run():
    geo=data("valencia_port_ground_readout","grd_annotation.json")
    cog=BoundedCog(geo["same_take_vh_cog_url"])
    with ThreadPoolExecutor(5) as work:
        read_att=work.submit(annotation)
        read_eop=work.submit(ranges)
        read_orbit=work.submit(attitude.target.orbit_with_body_retry)
        read_shapes=work.submit(previous.fixed_buildings)
        cog.header()
        att,ts,labels,q,angles=read_att.result()
        eop,eop_receipt=read_eop.result()
        orbit,orbit_receipt=read_orbit.result()
        shapes,chart_n,chart_bytes,chart_hash=read_shapes.result()
    # The precise-orbit file reader keeps a nine-node interval centered at the earlier diagnostic.
    covered=np.all(np.isfinite(orbit(ts)),axis=1)
    if covered.sum()<8:
        raise ValueError("Insufficient orbit states adjoining attested quaternion samples")
    diagnostic=physical_frame(orbit,ts[covered],q[covered],eop)
    stats=ground(orbit,ts,Slerp(ts,Rotation.from_quat(q)),eop,cog,shapes)
    result=dict(state="actual_grd_euler_roundtrip_and_candidate_mechanical_geometry_check",
                actual_scoring_area_km2=None, measured_electronic_pointing_solution=False,
                ais_read=False, raw_waveform_bytes=0, grd_pixel_values_read=False,
                source_grd=att, source_eop=eop_receipt, source_orbit=orbit_receipt,
                only_grd_georeference_header_bytes=cog.used, full_resolution_grd_tiles_decoded=sorted(cog.by_tile),
                published_building_count=chart_n, chart_bytes=chart_bytes, chart_sha256=chart_hash,
                tested_orientation_utc=[labels[i] for i in np.flatnonzero(covered)],
                euler_roundtrip=xml_euler_check(q,angles), mechanical_orientation_geometry=diagnostic,
                window_projection=stats)
    (HERE/"frames.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(result,flush=True)


if __name__ == "__main__":
    run()

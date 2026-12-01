"""Test an Earth-fixed measured orbit against archived radar-time/ground tie points, without AIS."""
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

from acquire import PRIVATE, ROOT, save

C = 299792458.
EPOCH = datetime(2024, 4, 3, 5, 24, 34, tzinfo=timezone.utc)
GPS_ORIGIN = datetime(1980, 1, 6, tzinfo=timezone.utc)
GPS_AT_REF = (EPOCH-GPS_ORIGIN).total_seconds()+18


def sec(iso):
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (dt.replace(tzinfo=timezone.utc)-EPOCH).total_seconds()


def fixed_xyz(lon_deg, lat_deg, height):
    latitude, longitude = np.deg2rad([lat_deg, lon_deg])
    flattening = 1/298.257223563
    e2 = flattening*(2-flattening)
    radius = 6378137./np.sqrt(1-e2*np.sin(latitude)**2)
    return np.array([(radius+height)*np.cos(latitude)*np.cos(longitude),
                     (radius+height)*np.cos(latitude)*np.sin(longitude),
                     (radius*(1-e2)+height)*np.sin(latitude)])


def embedded_orbit():
    rows = json.loads((PRIVATE/"ephemeris.json").read_text())
    groups = {}
    for r in rows:
        state = tuple(r[k] for k in ("x", "y", "z", "vx", "vy", "vz"))
        groups.setdefault(r["time_stamp"], set()).add(state)
    assert all(len(states)==1 for states in groups.values())
    times = np.array(sorted(groups), dtype=float)/2**24-GPS_AT_REF
    data = np.array([next(iter(groups[t])) for t in sorted(groups)])
    return times, CubicHermiteSpline(times, data[:, :3], data[:, 3:], extrapolate=False)


def annotation_orbit(xml):
    rows = xml.findall(".//orbitList/orbit")
    assert all(r.findtext("frame") == "Earth Fixed" for r in rows)
    times = [sec(r.findtext("time")) for r in rows]
    pos = [[float(r.findtext("position/"+s)) for s in "xyz"] for r in rows]
    vel = [[float(r.findtext("velocity/"+s)) for s in "xyz"] for r in rows]
    return CubicHermiteSpline(times, pos, vel, extrapolate=False)


def precise_orbit():
    path,=PRIVATE.glob("S1A_OPER_AUX_POEORB_*.EOF")
    rows=ET.parse(path).findall(".//OSV")
    nearby=[r for r in rows if abs(sec(r.findtext("UTC").removeprefix("UTC=")))<=160]
    times=[sec(r.findtext("UTC").removeprefix("UTC=")) for r in nearby]
    pos=[[float(r.findtext(k)) for k in ("X","Y","Z")] for r in nearby]
    vel=[[float(r.findtext(k)) for k in ("VX","VY","VZ")] for r in nearby]
    assert len(nearby)>20
    return CubicHermiteSpline(times,pos,vel,extrapolate=False)


def distribution(values):
    values = np.asarray(values)
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                abs_p95=float(np.quantile(abs(values), .95)), abs_max=float(np.max(abs(values))))


def zero_time(orbit, xyz, t, lo, hi):
    def condition(x):
        return np.dot(orbit(x)-xyz,orbit(x, 1))
    return brentq(condition, max(t-1,lo), min(t+1,hi),xtol=1e-10)


def main():
    times, embedded = embedded_orbit()
    precise=precise_orbit()
    methods = ("embedded", "grd", "precise")
    range_errors = {m: [] for m in methods}
    time_errors = {m: [] for m in methods}
    orbits,precise_difference = [],[]
    parents = {}
    for p in sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml")):
        xml = ET.parse(p)
        official = annotation_orbit(xml)
        for t in times:
            orbits.append(float(np.linalg.norm(official(t)-embedded(t))))
            precise_difference.append(float(np.linalg.norm(official(t)-precise(t))))
        accepted = 0
        for g in xml.findall(".//geolocationGridPoint"):
            t = sec(g.findtext("azimuthTime"))
            if t < times[0]+.15 or t > times[-1]-.15:
                continue
            xyz = fixed_xyz(*[float(g.findtext(s)) for s in ("longitude","latitude","height")])
            annotated = C/2*float(g.findtext("slantRangeTime"))
            for m, model in zip(methods, (embedded, official, precise)):
                max_time = (times[0],times[-1]) if m=="embedded" else (-100,100)
                zt = zero_time(model, xyz, t, *max_time)
                range_errors[m].append(float(np.linalg.norm(model(t)-xyz))-annotated)
                time_errors[m].append((zt-t)*1000)
            accepted += 1
        parents[p.stem] = accepted
    assert sum(parents.values())>50 and len(parents)==3
    save(ROOT/"grid_result.json", dict(
        orbit_time_utc_reference=EPOCH.isoformat(), onboard_unique_times=len(times),
        onboard_first_last_s_from_reference=[float(times[0]),float(times[-1])],
        orbit_position_difference_m=distribution(orbits),
        precise_vs_grd_orbit_position_difference_m=distribution(precise_difference),
        ground_grid_points_by_parent=parents,
        range_residual_relative_to_grd_m={m:distribution(x) for m,x in range_errors.items()},
        zero_doppler_time_residual_relative_to_grd_ms={m:distribution(x) for m,x in time_errors.items()},
        assumptions="WGS84 EPSG:4979 ellipsoidal height, Earth-fixed positions and velocities, Hermite interpolation, GPS minus UTC 18 s in 2024. Rows near the ends of the embedded orbit are omitted."))


if __name__=="__main__":
    main()

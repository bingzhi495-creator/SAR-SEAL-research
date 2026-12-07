"""Audit within-cell range and Doppler errors using the fixed Horten sea grid."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from pyproj import Geod, Transformer

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GRID = PUBLIC / "horten_311802_blind_grid_geometry"
C = 299792458.
N = 32
OFFSETS = {
    "east": (100,0), "west": (-100,0), "north": (0,100), "south": (0,-100),
    "northeast": (100,100), "northwest": (-100,100),
    "southeast": (100,-100), "southwest": (-100,-100),
}
WIDTHS = (8, 16, 24, 32)
RADII = (120, 200, 240)
PROBES = (0, .5, .95, 1.)


def q(values):
    return np.quantile(values, PROBES).tolist()


def travel_range(points, tx, orbit):
    """Same scalar two-way range formula as the blind replay, vectorized over cells."""
    depart = orbit(tx)
    outward = np.linalg.norm(points[:, None, :] - depart, axis=-1)
    travel = 2 * outward / C
    for _ in range(4):
        inbound = np.linalg.norm(points[:,None,:] - orbit(tx + travel),axis=-1)
        travel = (outward + inbound) / C
    return C * travel / 2


def spectra(delta, wave, dt):
    """Actual discrete coherent processing of the residual phase at unit amplitude."""
    n = delta.shape[-1]
    taper = np.hanning(n)
    carrier = np.exp((-4j*np.pi/wave) * (delta - delta[..., n//2, None]))
    fft = np.fft.fftshift(np.fft.fft(carrier*taper, axis=-1),axes=-1)
    energy = abs(fft)**2
    pooled = np.lib.stride_tricks.sliding_window_view(energy,3,axis=-1).sum(axis=-1)
    zero = n//2 - 1
    reference_fft = np.fft.fftshift(np.fft.fft(taper))
    baseline = float(np.sum(abs(reference_fft[n//2-1:n//2+2])**2))
    pool_db = lambda value: 10*np.log10(value / baseline)
    best_pool_db = pool_db(pooled[...,zero-6:zero+7].max(axis=-1))
    fixed_pool_db = pool_db(pooled[...,zero])
    direct_hz = -2 * (delta[..., -1] - delta[...,0]) / (wave*(n-1)*dt)
    return energy.argmax(axis=-1)-n//2, direct_hz, best_pool_db, fixed_pool_db


def aggregate(horiz, peak, direct, maximum, best_pool, fixed_pool, spacing, df):
    rec = dict(probes=maximum.size, horizontal_wgs84_m=q(horiz),
               slant_max_abs_m=q(maximum), slant_max_abs_bins=q(maximum/spacing),
               abs_residual_doppler_bins=q(abs(direct)/df),
               peak_bins={str(int(i)):int((peak==i).sum()) for i in np.unique(peak)},
               passed_search_centres=int((abs(peak)<=6).sum()),
               fft_vs_independent_rate_max_bins=float(np.max(abs(peak-direct/df))),
               conditioned_optimised_3bin_geometry_db=q(best_pool),
               conditioned_fixed_0_3bin_geometry_db=q(fixed_pool))
    rec["within_range_width"] = {str(w):int((maximum <= w*spacing).sum()) for w in WIDTHS}
    rec["xy_slab"] = {str(r):int((horiz<=r).sum()) for r in RADII}
    rec["xy_slab_but_outside_16"] = {str(r):int(((horiz<=r)&(maximum>16*spacing)).sum()) for r in RADII}
    return rec


def audit(rows, context):
    prior = json.loads((GRID/"results.json").read_bytes())
    assert len(rows) == 541 and prior["physical_plan_sha256"] == context["physical_plan_sha256"]
    spacing = context["range_sample_spacing_m"]
    dt = context["pri_seconds"]
    frequency = context["rf_hz"]
    df = 1/(N*dt)
    wave = C/frequency
    from_utm = Transformer.from_crs("EPSG:25832","EPSG:4326",always_xy=True)
    to_ecef = Transformer.from_crs("EPSG:4979","EPSG:4978",always_xy=True)
    geod = Geod(ellps="WGS84")
    xy = np.array([(r.easting_m,r.northing_m) for r in rows])
    geographic = np.asarray(from_utm.transform(*xy.T)).T
    pos = np.asarray(to_ecef.transform(*geographic.T,np.zeros(len(xy)))).T
    epoch = context["orbit_epoch_utc"]
    origin = (context["nominal_receive_utc"][0]-epoch).total_seconds()
    ids = np.asarray([r.start_pri for r in rows])[:,None] + np.arange(N)
    tx = origin + ids*dt - context["header_delay_seconds"]
    standard = travel_range(pos,tx,context["orbit"])
    if not np.isfinite(standard).all():
        raise ValueError("Invalid nominal geometric support.")
    zero = np.zeros((1,N))
    zz = spectra(zero,wave,dt)
    assert all(np.allclose(value,0) for value in zz)
    target_velocity = .8 * df * wave / 2
    synthetic = (np.arange(N) * dt * target_velocity)[None,:]
    calibrated = spectra(synthetic,wave,dt)
    assert int(calibrated[0][0]) == -1 and np.isclose(calibrated[1][0],-.8*df)

    columns = []
    for offset in OFFSETS.values():
        point = xy + offset
        lon,lat = from_utm.transform(*point.T)
        xyz = np.asarray(to_ecef.transform(lon,lat,np.zeros(len(point)))).T
        delta = travel_range(xyz,tx,context["orbit"]) - standard
        _,_,horiz = geod.inv(*geographic.T,lon,lat)
        peak,direct,pool,fixed = spectra(delta,wave,dt)
        if not np.isfinite(delta).all():
            raise ValueError("Failed within-cell orbit interpolation.")
        columns.append(np.column_stack((horiz,peak,direct,abs(delta).max(axis=1),pool,fixed)))
    values = np.stack(columns,axis=1)
    if np.max(abs(values[:,:,1] - values[:,:,2]/df)) > .50001:
        raise ValueError("The independent endpoint derivative disagrees with centre FFT bin.")
    full = np.array([row.is_full_water_cell for row in rows], dtype=bool)
    assert int(full.sum()) == 442

    scopes = {}
    for scope, data in (("all_centers",values),("full_water_cells",values[full])):
        scopes[scope] = {
            "all_offsets":aggregate(*data.reshape(-1,6).T,spacing,df),
            "cardinal":aggregate(*data[:,:4].reshape(-1,6).T,spacing,df),
            "diagonal":aggregate(*data[:,4:].reshape(-1,6).T,spacing,df),
            "directions":{key:aggregate(*data[:,i].T,spacing,df) for i,key in enumerate(OFFSETS)},
        }
        fit = data[:,:,3] <= 16*spacing
        scopes[scope]["grid_centres_all_eight_fit_16"] = int(fit.all(axis=1).sum())
        scopes[scope]["grid_centres_any_fit_16"] = int(fit.any(axis=1).sum())
    return dict(stats=scopes, protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                geometric_plan_sha256=context["physical_plan_sha256"], frequency_hz=frequency,
                native_range_spacing_m=spacing, native_doppler_spacing_hz=df, quantiles=PROBES,
                raw_science_bytes=0, ais_bytes=0, formal_scored_area_km2=0)


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("output",type=Path)
    options = args.parse_args()
    geometry = runpy.run_path(str(GRID/"geometry.py"))
    done = []
    geometry["apply_to_grid"](lambda rows, context: done.append(audit(rows,context)))
    result, = done
    body = (json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    with options.output.open("xb") as f:
        f.write(body)


if __name__ == "__main__":
    main()

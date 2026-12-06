"""Invert verified Annaba frequency residuals under a single stationary ground model."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import runpy

import numpy as np
from pyproj import Transformer
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
TOP = HERE.parent
APERTURE = TOP/"annaba_473c_native_aperture_control"
PREVIOUS = TOP/"annaba_473c_native_wrong_bin_repeat"
API = runpy.run_path(str(APERTURE/"study.py"))
RAW = API["RAW"]
EVENTS = (("minus_eight", -8, 0), ("plus_eight", 8, 1))
BLOCKS = ((32,96),(96,160),(160,224))
HEIGHTS = (0,35,70)
FILES = ("lock.json","results.json")
FROM_LOCAL = Transformer.from_crs(32632,4326,always_xy=True)
TO_LOCAL = Transformer.from_crs(4326,32632,always_xy=True)
ECEF = Transformer.from_crs(4979,4978,always_xy=True)


def solve_xy(f, obs, scaling):
    scale = np.asarray(scaling)
    def residual(xy):
        return (f(xy)-obs)/scale

    def jacobian(xy):
        step = np.eye(2)
        return np.column_stack([(residual(xy+e)-residual(xy-e))/2 for e in step])

    result = least_squares(residual,[0.,0.],bounds=(-10000.,10000.),jac=jacobian,
                           x_scale=500.,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    if not result.success:
        raise ValueError("The local two-observable inversion failed")
    return result.x,residual(result.x)*scale


def radial_position(target, tx, orbit):
    sent = orbit(tx)
    outgoing = np.linalg.norm(target-sent,axis=-1)
    rx = tx + 2*outgoing/RAW["C"]
    for _ in range(4):
        path = (outgoing+np.linalg.norm(target-orbit(rx),axis=-1))/2
        rx = tx + 2*path/RAW["C"]
    return path


def observed_range_frequency(path, dt, carrier):
    mean = path.mean()
    return np.array([mean, -2*carrier/RAW["C"]*((path-mean) @ dt)/(dt@dt)])


def read_sources():
    with ThreadPoolExecutor(max_workers=2) as pool:
        geometry = pool.submit(API["prepare"])
        production = pool.submit(RAW["load_production"])
        lock, data = geometry.result()
        orbit, fs, carrier, receipt, _ = production.result()
    if fs!=lock["range_sampling_hz"] or receipt!=lock["grd_production_receipts"]:
        raise ValueError("Independent production read does not match the exact source geometry")
    earlier = API["read"](PREVIOUS/"lock.json")
    for k in ("raw_group","grd_production_receipts","native_packet_receipt","window_starts","cmr_receipt"):
        if lock[k]!=earlier[k]:
            raise ValueError("Repeated peak geometry disagrees with the parent")
    return lock,data,orbit,carrier


def peak_observations(source, clock, label, frequency_offset, window_id):
    record=source[label][clock][window_id]
    if record["held_exact"]["target_beats_water_max"] != [0,1]:
        raise ValueError("Previously validated event is no longer found")
    v=record["nearby_offset_grid_for_two_fixed_sites"]
    central=np.array([v["central_range_lags"][1],v["central_frequency_quarter_bins"][1]])
    held=np.column_stack((np.asarray(v["held_range_minus_central_lags"])[:,1],
                          np.asarray(v["held_frequency_minus_central_quarter_bins"])[:,1]))
    delta=np.asarray([central+held[0],central,central+held[1]])
    obs=delta*[1,.25]+[0,frequency_offset]
    return obs, bool(abs(central[1])==4)


def run(output):
    prep, data, orbit, carrier = read_sources()
    _,_,_,_,_,times,_,_,h,fs,_,rho,lag,_ = data
    clock_offsets=np.array([h["rank"]*h["pri"],h["rank"]*h["pri"]+h["swst"]])
    metres=RAW["C"]/(2*fs)
    hertz=1/(64*h["pri"])
    origin=RAW["C"]/2*(h["rank"]*h["pri"]+h["swst"])
    centre=np.asarray(TO_LOCAL.transform(*RAW["locations"]()[1]))
    roles=API["read"](PREVIOUS/"results.json")["by_frequency_band_and_clock"]
    lock=RAW["save"](output,"lock.json",{
        "protocol_sha256": RAW["digest"](HERE/"PROTOCOL_ZH.md"),
        "code_sha256": RAW["digest"](Path(__file__)),
        "geometry_sha256": RAW["digest"](APERTURE/"lock.json"),
        "peak_measurements_sha256": RAW["digest"](PREVIOUS/"results.json"),
        "public_production":prep["grd_production_receipts"],"packets":prep["native_packet_receipt"],
        "source_window_starts":prep["window_starts"],"event_bands":EVENTS,
        "length64_spacing_hz":hertz,"range_pixel_metres":metres,"heights_above_ellipsoid":HEIGHTS,
    })
    result, coordinates = {}, {}
    max_residual=np.zeros(2)
    corner_error=np.array(list(product((-.5*metres,.5*metres),(-.125*hertz,.125*hertz))))
    for label,separation,aperture in EVENTS:
        event={}
        for clock in range(2):
            observations, edge=peak_observations(roles,clock,label,separation,aperture)
            rows={}
            for height in HEIGHTS:
                fits=[]
                details=[]
                for (a,b),(range_lag,residual_frequency) in zip(BLOCKS,observations,strict=True):
                    receive=times[aperture,a:b]
                    dt=receive-receive.mean()
                    transmit=receive-clock_offsets[clock]
                    path35=rho[clock,aperture,0,1,a:b]
                    _,nominal_frequency=observed_range_frequency(path35,dt,carrier)
                    obs=np.array([origin+metres*(lag[clock,aperture,0,1,a:b].mean()+range_lag),
                                  nominal_frequency+hertz*residual_frequency])

                    def forward(offset):
                        lonlat=FROM_LOCAL.transform(*(centre+offset))
                        target=np.asarray(ECEF.transform(*lonlat,height))
                        return observed_range_frequency(radial_position(target,transmit,orbit),dt,carrier)

                    reference=forward(np.zeros(2))
                    fitted,error=solve_xy(forward,obs,(metres,hertz/4))
                    neighbours=np.asarray([solve_xy(forward,obs+delta,(metres,hertz/4))[0] for delta in corner_error])
                    max_residual=np.maximum(max_residual,abs(error))
                    distances=np.linalg.norm(neighbours,axis=1)
                    details.append({
                      "source_residual_bins":float(residual_frequency),
                      "reference_same_point_frequency_residual_hz":float(np.round(obs[1]-reference[1],5)),
                      "reference_same_point_range_residual_m":float(np.round(obs[0]-reference[0],5)),
                      "fitted_distance_from_reference_m":float(np.round(np.linalg.norm(fitted),3)),
                      "corner_distances_from_reference_m":[float(round(distances.min(),3)),
                                                          float(round(distances.max(),3))],
                      "largest_corner_delta_from_fit_m":float(np.round(np.linalg.norm(neighbours-fitted,axis=1).max(),3)),
                      "exact_fit_is_within_100m":bool(np.linalg.norm(fitted)<=100),
                      "any_of_four_quanta_corners_within_100m":bool((distances<=100).any()),
                    })
                    fits.append(fitted)
                rows[height]={"three_segments":details,
                              "max_pairwise_fixed_fit_distance_m":float(np.round(pdist(fits).max(),3))}
                coordinates[label,clock,height]=np.asarray(fits)
            event[clock]={"central_peak_at_declared_frequency_band_edge":edge,"by_height":rows}
        result[label]=event
    distances={}
    for c in range(2):
        distances[c]={h:float(np.round(np.linalg.norm(
            coordinates["minus_eight",c,h][1]-coordinates["plus_eight",c,h][1]),3)) for h in HEIGHTS}
    if np.any(max_residual>[.001,.001]):
        raise ValueError("Independent forward evaluation failed inversion tolerance: "+str(max_residual))
    RAW["save"](output,"results.json",{"lock_sha256":lock,"stationary_local_hypothesis":result,
       "between_events_central_fit_m":distances,"maximum_forward_residual_range_m_and_hz_quantized":np.round(max_residual,8).tolist(),
       "new_echo_bytes":0,"positions_persisted":False,"formal_confirmation_scored":False})
    print("Separation between fixed-location explanations, metres",distances,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    opts=cli.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="geo_replay_",dir=HERE) as scratch:
            dest=Path(scratch)
            run(dest)
            if any((dest/f).read_bytes()!=(HERE/f).read_bytes() for f in FILES):
                raise ValueError("Independent inverse geometry replay changed")
        RAW["save"](HERE,"verification.json",{"byte_exact":{f:RAW["digest"](HERE/f) for f in FILES}})
    else:
        run(HERE)

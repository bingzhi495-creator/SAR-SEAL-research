"""Audit directional aliasing using only CPHD header, XML and locked PVP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import requests
from scipy.ndimage import binary_erosion
import shapely
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PRIOR = PUBLIC / "suez_nested_civil_rd"
LIMIT = 1 << 20
RADII = (120, 200, 250)
LENGTHS = (64, 128, 256)
QUANTILES = (0, .05, .25, .5, .75, .95, 1)


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def catalogue(address):
    for use_proxy in (False, True, True):
        with requests.Session() as session:
            session.trust_env = use_proxy
            session.auth = lambda request: request
            try:
                with session.get(address, timeout=(8, 13), stream=True) as response:
                    response.raise_for_status()
                    data = response.raw.read(32_769, decode_content=True)
                break
            except requests.RequestException as error:
                last_error = error
    else:
        raise last_error
    if len(data) > 32_768:
        raise ValueError("Unexpected STAC size")
    return shape(json.loads(data)["geometry"]), len(data)


def axis(pvp, frequency_count, c):
    f0, spacing = pvp["SC0"], pvp["SCSS"]
    df = float(np.median(spacing))
    low = float(np.max(np.maximum(f0, pvp["FX1"])))
    high = float(np.min(np.minimum(f0 + (frequency_count-1)*spacing, pvp["FX2"])))
    first = np.maximum(np.ceil((low-f0)/spacing-1e-10).astype(int), 0)
    last = np.minimum(np.floor((high-f0)/spacing+1e-10).astype(int), frequency_count-1)
    samples = int(np.min(last-first+1))
    delay = np.fft.fftshift(np.fft.fftfreq(samples, df))
    delay = delay[(delay >= np.max(pvp["TOA1"])) & (delay <= np.min(pvp["TOA2"]))]
    # Match the native view's round-trip range conversion before the query interpolation.
    delay = 2 * (c*delay/2) / c
    tx = pvp["TxTime"]
    slow = (tx[-1]-tx[0]) / (len(tx)-1)
    x = tx-tx.mean()
    df_doppler = np.diff(np.fft.fftshift(np.fft.fftfreq(len(tx),slow)))[0]
    return dict(delay=delay, carrier_hz=float(np.median(f0+first*spacing)),
                dfd=float(df_doppler), slope=x/np.dot(x,x), samples=samples)


def predict(points, pvp, definitions, sign, c):
    transmitter, receiver, srp = (pvp[name] for name in ("TxPos", "RcvPos", "SRPPos"))
    path_reference = np.linalg.norm(transmitter-srp,axis=1) + np.linalg.norm(receiver-srp,axis=1)
    frequency = {n: np.empty(len(points)) for n in LENGTHS}
    valid = {n: np.empty(len(points), dtype=bool) for n in LENGTHS}
    for first in range(0,len(points),512):
        index = slice(first,first+512)
        position = points[index,None,:]
        delay = (np.linalg.norm(transmitter-position,axis=2) + np.linalg.norm(receiver-position,axis=2)
                 - path_reference)/c
        for n in LENGTHS:
            pref = definitions[n]
            local = delay[:,pref["window"]]
            frequency[n][index] = sign*pref["carrier_hz"]*(local@pref["slope"])
            d = pref["delay"]
            index_delay = (local.mean(axis=1)-d[0])/(d[1]-d[0])
            valid[n][index] = (np.floor(index_delay)>=0)&(np.floor(index_delay)<len(d)-1)
    return frequency, valid


def separation(f, n, df):
    bins = f / df
    circ = np.abs((2*bins+n/2)%n-n/2)
    pos = (bins+n/2)%n
    rev = (-bins+n/2)%n
    nearest_equal = np.rint(pos)%n == np.rint(rev)%n
    same_linear_cells = np.floor(pos)==np.floor(rev)
    return circ, nearest_equal, same_linear_cells


def summarize(f, n, df):
    d, equal, linear = separation(f,n,df)
    count = len(d)
    threshold = {str(k):int((d<k).sum()) for k in (.25,.5,1.,2.)}
    return dict(eligible_cells=count, aliased_separation_quantiles_bins=
                 [float(v) for v in np.quantile(d,QUANTILES)] if count else [],
                strict_less_than_bins_count=threshold, nearest_bin_equal_count=int(equal.sum()),
                interpolation_left_bin_equal_count=int(linear.sum()))


def run(research, site_lonlat):
    sys.path[:0] = [str(research / "tools_local"), str(research / "denmark_rd_blind_search"),
                    str(PUBLIC / "public_motion_rd_transfer")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile, geometry
    from sample import C, metadata, pvp_array
    from search import ring_sum
    prior = read_json(PRIOR / "lock.json")
    scored = read_json(PRIOR / "score.json")
    assert scored["chronological_lock_sha256"] == sha(PRIOR / "lock.json")
    cphd, cb = catalogue(prior["cphd_stac"])
    focused, fb = catalogue(prior["companion_stac"])
    assert cb+fb<LIMIT
    foot = cphd.intersection(focused)

    class MetadataOnly(MemoryPhaseFile):
        allowed = None

        def part(self, start, amount):
            if self.total_read+amount+cb+fb>LIMIT:
                raise ValueError("Metadata-only cap reached")
            if self.allowed is not None:
                lo, hi = self.allowed
                if not lo <= start < start + amount <= hi:
                    raise ValueError("Request leaves the allowed PVP block")
            return super().part(start,amount)

    asset = MetadataOnly(prior["source"])
    asset.session.trust_env = False
    try:
        info = metadata(asset)
        header_bytes = asset.total_read
        pvp_start, pvp_size = info[2]["PVP"]
        asset.allowed = (pvp_start, pvp_start+pvp_size)
        assert pvp_start+pvp_size <= info[2]["SIGNAL"][0]
        length = prior["pulse_lengths"]["256"]
        _, pvp = pvp_array(asset, info, length["first_vector"], 256)
        assert prior["etag"] == asset.etag and np.all(pvp.get("SIGNAL",1)==1)
        product_bytes = asset.total_read
    finally:
        asset.close()
    definitions = {}
    previous = prior["pulse_lengths"]
    for n in LENGTHS:
        first = (256-n)//2
        assert length["first_vector"]+first == previous[str(n)]["first_vector"]
        window = slice(first,first+n)
        spec = axis({k:v[window] for k,v in pvp.items()},
                    previous[str(n)]["verified_transform"]["original_frequency_samples"], C)
        np.testing.assert_allclose(spec["dfd"],previous[str(n)]["doppler_grid_step_hz"],rtol=1e-13)
        assert spec["samples"]==previous[str(n)]["verified_transform"]["analyzed_frequency_samples"]
        spec["window"] = window
        definitions[n] = spec
    _, xml, _, sign, _ = info
    grid, _, plane = geometry(xml)
    world = Transformer.from_crs(4978,4326,always_xy=True)
    lon, lat, _ = world.transform(*np.moveaxis(grid,-1,0))
    active = plane & shapely.intersects_xy(foot,lon,lat)
    assert int(active.sum()) == prior["footprint_grid_cells"]
    points = grid[active]
    frequency, valid = predict(points,pvp,definitions,sign,C)
    support = np.zeros(active.shape,dtype=bool)
    support[active] = np.logical_and.reduce(list(valid.values()))
    assert all(int(v.sum())==prior["support"]["physically_valid_by_length"][str(n)] for n,v in valid.items())
    assert int(support.sum())==prior["support"]["physically_valid_all_nine_arms"]
    core = binary_erosion(support) & (ring_sum(support.astype("i4"))>=36)
    assert int(core.sum())==prior["support"]["scoreable_common_cells"]
    measured = core[active]
    to_utm = Transformer.from_crs(4978,32636,always_xy=True)
    to_xyz = Transformer.from_crs(4326,4978,always_xy=True)
    anchored = np.asarray(to_xyz.transform(*site_lonlat,0.))
    x,y,_ = to_utm.transform(*points.T)
    sx,sy,_ = to_utm.transform(*anchored)
    distance = np.hypot(x-sx,y-sy)
    nearest = np.flatnonzero(measured)[np.argmin(distance[measured])]
    np.testing.assert_allclose(distance[nearest],scored["official_reference_scoreable_grid_distance_m"],atol=1e-6,rtol=0)
    direct,direct_valid = predict(anchored[None],pvp,definitions,sign,C)
    out = {}
    for n in LENGTHS:
        df = definitions[n]["dfd"]
        direct_sep = separation(direct[n],n,df)
        out[str(n)] = dict(native_fft_bins=n, native_doppler_spacing_hz=df, modulo_hz=n*df,
            geometric_exact_incident_point_in_delay_support=bool(direct_valid[n][0]),
            report_point_aliased_separation_bins=float(direct_sep[0][0]),
            closest_scoreable_cell_aliased_separation_bins=float(separation(frequency[n][nearest:nearest+1],n,df)[0][0]),
            full_same_scored_grid=summarize(frequency[n][measured],n,df),
            radii_m={str(r):summarize(frequency[n][measured & (distance<=r)],n,df) for r in RADII})
    shells = {}
    for lookup in ("n256_true", "n256_opposite"):
        summary = scored["arms"][lookup]
        radius_200 = summary["by_radius_m"]["200"]
        if radius_200["best_rank"] == 1 and radius_200["top20"] == 1:
            expected = summary["closest_top20_m"]
            shell = measured & np.isclose(distance, expected, atol=1e-6, rtol=0)
            shells[lookup] = summarize(frequency[256][shell], 256, definitions[256]["dfd"])
    result = dict(source=prior["source"], source_etag=prior["etag"],
                  prior_nested_lock_sha256=sha(PRIOR / "lock.json"),
                  prior_reference_report= scored["official_flag_report"],
                  prior_reference_report_sha256=scored["reference_document_sha256"],
                  byte_cap=LIMIT, cphd_header_xml_bytes=header_bytes,
                  cphd_locked_256_pvp_bytes=product_bytes-header_bytes,
                  phase_and_companion_stac_bytes=cb+fb, total_new_remote_payload_bytes=product_bytes+cb+fb,
                  waveform_bytes=0, support_matches_nested_lock=True,
                  closest_scoreable_grid_m=float(distance[nearest]), per_length=out, quantiles=QUANTILES,
                  prior_rank_one_range_shell_comparison=shells, shell_match_tolerance_m=1e-6)
    with (HERE / "diagnostic.json").open("x",encoding="utf8") as dest:
        json.dump(result,dest,indent=2,allow_nan=False)
        dest.write("\n")
    for n,row in out.items():
        print(n,"reference separation",row["report_point_aliased_separation_bins"],
              "full within one bin",row["full_same_scored_grid"]["strict_less_than_bins_count"]["1.0"],
              "near",[(k,v["eligible_cells"],v["strict_less_than_bins_count"]["1.0"]) for k,v in row["radii_m"].items()],
              flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research",type=Path)
    anchor=json.load(sys.stdin)
    assert len(anchor)==2
    run(parser.parse_args().research, anchor)


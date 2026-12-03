"""Freeze a public whole common-footprint RD ranking before evaluating an external anchor."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_erosion
import shapely
from shapely.geometry import box, shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
CAT = "https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2025/capella-open-data-2025-03/capella-open-data-2025-03-12/"
KEY = "CAPELLA_C13_SM_CPHD_VV_20250312101605_20250312101623"
PHASE = "https://capella-open-data.s3.us-west-2.amazonaws.com/data/2025/3/12/" + KEY + "/" + KEY + ".cphd"
CONTROL_BINS = 16
PULSES = 64
LIMIT = 4 << 20
ARMS = ("true_rd", "opposite_doppler", "plus_16_doppler_bins")


def utc(epoch, value):
    return (epoch + timedelta(seconds=float(value))).isoformat()


def run(research, local, receipt):
    sys.path[:0] = [str(research / "tools_local"),
                    str(research / "denmark_rd_blind_search"),
                    str(PUB / "public_motion_rd_transfer")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile, geometry, view_readout, alerts, companion_footprint
    from sample import metadata, pvp_array, read_window, calculate
    from search import ring_sum, score_grid
    if receipt.exists():
        raise FileExistsError("Use a distinct locked output for any independent rerun")
    focused = KEY.replace("_CPHD_", "_GEO_")
    cat = CAT + KEY + "/" + KEY + ".json"
    geo = CAT + focused + "/" + focused + ".json"
    footprint = companion_footprint({"catalogue_item": cat, "gec_catalogue_item": geo})
    boundary = box(*footprint.bounds)
    ocean = json.loads((local.parent / "independent_pass_inventory/catalog_cache/ocean.json").read_bytes())["features"]
    water = unary_union([shapely.make_valid(f).intersection(boundary)
                         for row in ocean if (f := shape(row["geometry"])).intersects(boundary)])
    supported = footprint.intersection(water)
    assert supported.is_valid and not supported.is_empty

    class Capped(MemoryPhaseFile):
        def part(self, start, amount):
            if self.total_read + amount > LIMIT:
                raise ValueError("CPHD capped at four MiB")
            return super().part(start, amount)

    payload = Capped(PHASE)
    try:
        info = metadata(payload)
        _, xml, _, sign, data_format = info
        channel, head = pvp_array(payload, info, 0, 1)
        vectors = int(channel.findtext("NumVectors"))
        _, tail = pvp_array(payload, info, vectors - 1, 1)
        raw, central, first = read_window(payload, info, rank_fraction=0.5, pulse_count=PULSES)
        spectrum = calculate(sign, raw, central)
        del raw
        meters = Transformer.from_crs(4978, 32631, always_xy=True)
        wgs = Transformer.from_crs(4978, 4326, always_xy=True)
        grid, basis, plane = geometry(xml)
        lon, lat, _ = wgs.transform(*np.moveaxis(grid, -1, 0))
        active = plane & shapely.intersects_xy(supported, lon, lat)
        points = grid[active]
        zeros = np.zeros((1, 3))
        epoch = central["TxTime"].mean()
        z = [view_readout(points, zeros, epoch, central, spectrum, sign)[0],
             view_readout(points, zeros, epoch, central, spectrum, -sign)[0]]
        spectrum["power"] = np.roll(spectrum["power"], -CONTROL_BINS, axis=0)
        z.append(view_readout(points, zeros, epoch, central, spectrum, sign)[0])
        product = []
        for a in z:
            image = np.full(plane.shape, np.nan, np.float32)
            image[active] = a
            product.append(image)
        valid = active & np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in product])
        count = ring_sum(valid.astype("i4"))
        interior = binary_erosion(valid) & (count >= 36)
        values = [score_grid(v, valid, interior, count) for v in product]
        core = interior & np.logical_and.reduce([np.isfinite(a) for a in values])
        x, y, _ = meters.transform(*np.moveaxis(grid, -1, 0))
        points_xy = np.stack((x, y), axis=-1)
        per_arm = {name: alerts(np.where(core, v, -np.inf), core, points_xy)
                   for name, v in zip(ARMS, values, strict=True)}
        local.mkdir(exist_ok=True)
        lock = local / "blind_bank.npz"
        with lock.open("xb") as f:
            np.savez_compressed(f, core=core, basis=basis, first_grid_point=grid[0, 0], active=active, **per_arm)
        epoch = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        stamps = {}
        for k in ("TxTime", "RcvTime"):
            stamps[k] = [utc(epoch, head[k][0]), utc(epoch, tail[k][0])]
            stamps["central_" + k] = [utc(epoch, central[k][0]), utc(epoch, central[k][-1])]
        result = dict(phase=PHASE, phase_stac=cat, focused_stac=geo, signal_binary_format=data_format,
                      domain=xml.findtext("Global/DomainType"), nominal_sample_shape=plane.shape,
                      byte_cap=LIMIT, received_bytes=payload.total_read, source_etag=payload.etag,
                      full_vectors=vectors, first_central_vector=first, central_vectors=len(central["TxTime"]),
                      timing_stamps=stamps, transform_receipt=spectrum["aq"], spacing_m=24,
                      nominal_grid_cells=int(active.sum()), physically_valid_cells=int(valid.sum()),
                      joint_scoring_cells=int(core.sum()), joint_sampled_area_km2=float(core.sum()*24**2/1e6),
                      candidate_count={name: len(per_arm[name]) for name in ARMS},
                      z4_count={name: int((per_arm[name][:, 0]>=4).sum()) for name in ARMS},
                      lock_sha256=sha256(lock.read_bytes()).hexdigest(),
                      flow_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        with receipt.open("x", encoding="utf8") as r:
            json.dump(result, r, indent=2, allow_nan=False)
            r.write("\n")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        payload.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    run(args.research, args.scratch, args.receipt)


"""Lock three fixed CPHD windows on common geometry before an independent reference reread."""
import argparse
from datetime import datetime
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
sys.path.insert(0, str(PUB / "north_sea_anchored_case"))
from blind import CAT, KEY, PHASE, CONTROL_BINS, PULSES, ARMS, utc

FRACTIONS = (0.25, 0.50, 0.75)
LIMIT = 12 << 20
STEP = 24
POOL_NAMES = tuple("all_min_" + k for k in ARMS)
CENTRAL_NAMES = tuple("mid_only_" + k for k in ARMS)


def translated_grid(phase_xml, supported, geometry, coordinate_converter):
    large_grid, basis, plane = geometry(phase_xml)
    lon, lat, _ = coordinate_converter.transform(*np.moveaxis(large_grid, -1, 0))
    active = plane & shapely.intersects_xy(supported, lon, lat)
    del lon, lat
    iy, ix = np.nonzero(active)
    bounds = (slice(int(iy.min()), int(iy.max()) + 1), slice(int(ix.min()), int(ix.max()) + 1))
    return large_grid[bounds].copy(), basis, active[bounds].copy()


def run(research, scratch, receipt, protocol):
    sys.path[:0] = [str(research / "tools_local"),
                    str(research / "denmark_rd_blind_search"),
                    str(PUB / "public_motion_rd_transfer")]
    from pyproj import Transformer
    from measure import MemoryPhaseFile, geometry, view_readout, alerts, companion_footprint
    from sample import metadata, read_window, calculate
    from search import ring_sum, score_grid
    if receipt.exists():
        raise FileExistsError("Use a new path for any rerun")
    focused = KEY.replace("_CPHD_", "_GEO_")
    cat = CAT + KEY + "/" + KEY + ".json"
    geo = CAT + focused + "/" + focused + ".json"
    compatible = companion_footprint({"catalogue_item": cat, "gec_catalogue_item": geo})
    boundary = box(*compatible.bounds)
    ocean_path = scratch.parent / "independent_pass_inventory/catalog_cache/ocean.json"
    ocean = json.loads(ocean_path.read_bytes())["features"]
    water = unary_union([shapely.make_valid(g).intersection(boundary)
                         for r in ocean if (g := shape(r["geometry"])).intersects(boundary)])
    supported = compatible.intersection(water)

    class Capped(MemoryPhaseFile):
        def part(self, start, amount):
            if self.total_read + amount > LIMIT:
                raise ValueError("CPHD capped at twelve MiB")
            return super().part(start, amount)

    payload = Capped(PHASE)
    try:
        meta = metadata(payload)
        _, xml, _, sign, _ = meta
        stamp = datetime.fromisoformat(xml.findtext("Global/Timeline/CollectionStart").replace("Z", "+00:00"))
        wgs = Transformer.from_crs(4978, 4326, always_xy=True)
        grid, basis, active = translated_grid(xml, supported, geometry, wgs)
        xyz = grid[active]
        zeros = np.zeros((1, 3))
        views, clocks = [], []
        for fraction in FRACTIONS:
            raw, central, start = read_window(payload, meta, rank_fraction=fraction, pulse_count=PULSES)
            rd = calculate(sign, raw, central)
            del raw
            center = central["TxTime"].mean()
            values = [view_readout(xyz, zeros, center, central, rd, sign)[0],
                      view_readout(xyz, zeros, center, central, rd, -sign)[0]]
            rd["power"] = np.roll(rd["power"], -CONTROL_BINS, axis=0)
            values.append(view_readout(xyz, zeros, center, central, rd, sign)[0])
            layers = np.full((len(values), *active.shape), np.nan, np.float32)
            layers[:, active] = values
            views.append(layers)
            clocks.append(dict(fraction=fraction, first_vector=start, width=len(central["TxTime"]),
                               tx_utc=[utc(stamp, t) for t in central["TxTime"][[0, -1]]],
                               rcv_utc=[utc(stamp, t) for t in central["RcvTime"][[0, -1]]],
                               transform_receipt=rd["aq"]))
            print("Read and scored geometry for fraction", fraction, "received bytes", payload.total_read, flush=True)
        support = np.stack([np.all(np.isfinite(layers) & (layers > 0), axis=0) for layers in views])
        counter = support.sum(axis=0)
        common = np.all(support, axis=0)
        ring = ring_sum(common.astype("i4"))
        interior = binary_erosion(common) & (ring >= 36)
        layers = np.stack([[score_grid(a, common, interior, ring) for a in x] for x in views])
        core = interior & np.all(np.isfinite(layers), axis=(0, 1))
        arrays = np.concatenate((layers.min(axis=0), layers[1]), axis=0)
        meters = Transformer.from_crs(4978, 32631, always_xy=True)
        tx, ty, _ = meters.transform(*np.moveaxis(grid, -1, 0))
        xy = np.stack((tx, ty), axis=-1)
        names = POOL_NAMES + CENTRAL_NAMES
        by_arm = {}
        for name, layer in zip(names, arrays, strict=True):
            by_arm[name] = alerts(np.where(core, layer, -np.inf), core, xy) if core.any() else np.empty((0, 3))
        scratch.mkdir(exist_ok=True)
        bank = scratch / "ranked_three_windows.npz"
        with bank.open("xb") as f:
            np.savez_compressed(f, core=core, active=active, support=support, basis=basis,
                                first_grid_point=grid[0, 0], **by_arm)
        record = dict(fraction_windows=clocks, phase=PHASE, phase_stac=cat, focused_stac=geo,
                      source_etag=payload.etag, byte_cap=LIMIT, received_bytes=payload.total_read,
                      nominal_grid_cells=int(active.sum()), spacing_m=STEP, union_cells=int((counter>0).sum()),
                      per_distinct_windows={str(i):int((active & (counter==i)).sum()) for i in range(4)},
                      each_window_actual_cells=[int(v.sum()) for v in support], common_cells=int(common.sum()),
                      common_scored_cells=int(core.sum()), common_scored_area_km2=float(core.sum()*STEP**2/1e6),
                      rank_counts={k:len(v) for k,v in by_arm.items()},
                      z4_counts={k:int((v[:,0]>=4).sum()) for k,v in by_arm.items()},
                      lock_sha256=sha256(bank.read_bytes()).hexdigest(),
                      protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
                      code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        with receipt.open("x", encoding="utf8") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
        print(json.dumps(record, indent=2), flush=True)
    finally:
        payload.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("research", "scratch", "receipt", "protocol"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.research, args.scratch, args.receipt, args.protocol)


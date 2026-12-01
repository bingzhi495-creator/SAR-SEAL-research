"""Process the remaining complete IW3 baseline bursts in acquisition order, without AIS input."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from shapely import prepare
from shapely.geometry import box, shape
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = HERE / "private"
sys.path.insert(0, str(ROOT / "static_land_transfer"))
import intake
from transfer import centres
from acquire import PRIVATE, save
from range_support import GEO, prescription
from static_profiles import shapefile
sys.path.insert(0, str(ROOT / "rd_power_land"))
from encode import main as encode
from project import project
from pyproj import Transformer


def roster():
    features = json.loads(GEO.read_text())["features"]
    iw3 = [i for i, f in enumerate(features) if f["properties"]["swath"] == "IW3"]
    if len(iw3) != 12 or iw3[:2] != [1, 4]:
        raise ValueError("The independent raw burst catalogue changed")
    return features, iw3[2:]


def map_sea(index, feature, work):
    power = np.load(work / f"power_{index}.npy", mmap_mode="r", allow_pickle=False)
    clock = json.loads((work / f"power_clock_{index}.json").read_text())
    packets = json.loads((work / "timing.json").read_text())
    polygon = shape(feature["geometry"])
    area = polygon.envelope.buffer(.03)
    with shapefile.Reader(str(ROOT / "geometry_local/ne_10m_land.zip")) as reader:
        land = unary_union([shape(item.__geo_interface__).intersection(area) for item in reader.iterShapes()
                            if box(*item.bbox).intersects(area)])
    sea = area.difference(land)
    prepare(polygon)
    prepare(sea)
    projection = Transformer.from_crs(4978,32633,always_xy=True)
    parts = []
    for annotation in sorted(PRIVATE.glob("S1A_IW_GRDH_*.xml")):
        data = centres(annotation, polygon, sea, 12)
        if data is None:
            continue
        valid, xyz, ref, _ = data
        if not valid.any():
            continue
        xml = ET.parse(annotation)
        rule = prescription(index, xml, packets)
        if power.shape[-1] != rule["n"]:
            raise ValueError("Timing and recorded fast-time support differ")
        geo = dict(fs=rule["fs"], physical_range_origin_s=rule["origins"]["physical_nominal"],
                   carrier_hz=float(xml.findtext(".//radarFrequency")))
        response, support = project(power, {"xyz":xyz}, clock, geo, return_support=True)
        keep = support > 0
        whole = np.zeros(valid.shape, dtype=bool)
        whole[valid] = keep
        rd = np.full(valid.shape, np.nan)
        rd[whole] = response[0,keep]
        ref[~whole] = np.nan
        center = xyz[:,keep].mean(axis=0)
        xy = np.stack(projection.transform(*center.T)[:2], axis=1)
        suffix = f"{index}_12_{annotation.stem[-4:]}"
        np.savez(work / f"sea_{suffix}.npz", xy=xy, reference=ref, power=rd, mask=whole)
        parts.append(dict(suffix=suffix, eligible_ocean_grid_cells=int(whole.sum()),
                          incomplete_fast_time_support=int((~keep).sum()), all_windows_in_range=int((support == 85).sum())))
    return dict(group=index, grid_spacing_m_approx=120, parts=parts,
                geometry="fixed signed Doppler and per-burst acquisition/GRD timing", used_ais=False)


def run(selected=None):
    features, indices = roster()
    if selected is not None and not set(selected) <= set(indices):
        raise ValueError("Outside the predetermined ten additional complete IW3 bursts")
    for index in indices if selected is None else selected:
        report = HERE / f"blind_{index}_120.json"
        work = LOCAL / str(index)
        work.mkdir(parents=True, exist_ok=True)
        if report.is_file():
            done = json.loads(report.read_text())
            if all((work / f"sea_{p['suffix']}.npz").is_file() for p in done["parts"]):
                continue
        metadata_ready = all((work / name).is_file() for name in ("archive_echo_zarr.json", "archive_zarr.json"))
        intake.main(index, work, HERE / f"intake_{index}.json", work if metadata_ready else None)
        if not ((HERE / f"encoding_{index}.json").is_file() and (work / f"power_{index}.npy").is_file()
                and (work / f"power_clock_{index}.json").is_file()):
            encode(index, work / "native_rc.npy", work / "timing.json", work, HERE)
        save(report, map_sea(index, features[index], work))
        print("completed group", index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="*", type=int)
    opts = parser.parse_args()
    run(opts.groups or None)

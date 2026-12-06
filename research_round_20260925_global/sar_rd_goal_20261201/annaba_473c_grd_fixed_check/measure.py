"""Measure same-pass E297 focused VV on fixed historical jetties and matched sea-side windows."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator
import tifffile


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
HISTORICAL = PUBLIC / "annaba_473c_historical_fixed_reference"
sys.path.insert(0, str(HISTORICAL))
from probe import GRD_S3, TiffRanges, public  # Reuse the independently verified same-capture Range reader.


PRODUCT = "S1B_IW_GRDH_1SDV_20200628T172813_20200628T172842_022237_02A342_E297.SAFE"
CROP_ORIGIN = np.array([390490., 4085690.])
SIZE = (7, 11, 17)
CONTROL_X = (124, 145, 166)
CONTROL_Y = (64, 86, 108)
WGS_TO_UTM = Transformer.from_crs(4326, 32632, always_xy=True)


class GrdRanges(TiffRanges):
    """Accept TIFF numeric tag reads in addition to ordinary bytes."""
    def readinto(self, buffer):
        target = memoryview(buffer).cast("B")
        data = self.read(len(target))
        target[:len(data)] = data
        return len(data)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_centres():
    previous = read_json(HISTORICAL / "receipt.json")
    manual = read_json(HISTORICAL / "VISUAL_REVIEW.json")
    scenes = list(manual["dates"].values())
    expected = next(entry for entry in previous["sar"] if entry["name"] == PRODUCT)
    if not all(expected["anchors_inside"].values()):
        raise ValueError("Exact same-capture GRD does not cover both historical neighborhoods")
    fixed = {key: np.mean([scene[key] for scene in scenes], axis=0)
             for key in previous["anchors"]}
    comparison = {f"sea_{col}_{row}": np.array([col, row], dtype=float)
                  for row in CONTROL_Y for col in CONTROL_X}
    return {key: (CROP_ORIGIN + point * np.array([10., -10.]))
            for key, point in (fixed | comparison).items()}, list(fixed), list(comparison), expected


def annotation():
    body, receipt = public(GRD_S3 + "annotation/iw-vv.xml", cap=2_100_000)
    root = ElementTree.fromstring(body)
    header = root.find("adsHeader")
    fields = ("missionId", "productType", "mode", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")
    ids = {key: header.findtext(key) for key in fields}
    if tuple(ids.values()) != ("S1B", "GRD", "IW", "22237", str(int("02A342", 16)), "VV"):
        raise ValueError(f"Unexpected Sentinel annotation identity {ids}")
    frame = root.find("imageAnnotation/imageInformation")
    spacing = [float(frame.findtext(name)) for name in ("rangePixelSpacing", "azimuthPixelSpacing")]
    dims = [int(frame.findtext(name)) for name in ("numberOfLines", "numberOfSamples")]
    tags = ("pixel", "line", "longitude", "latitude", "height")
    grid = root.find("geolocationGrid/geolocationGridPointList")
    arrays = np.asarray([[float(node.findtext(tag)) for tag in tags] for node in grid])
    if int(grid.attrib["count"]) != len(arrays):
        raise ValueError("Image annotation tiepoint count disagrees with its header")
    timing = {key: header.findtext(key) for key in ("startTime", "stopTime")}
    return arrays, dict(**ids, **timing, dims=dims, nominal_pixel_spacing_m=spacing, evidence=receipt)


def positions(ties, centres, keep):
    pixel = ties[:, :2]
    east, north = WGS_TO_UTM.transform(ties[:, 2], ties[:, 3])
    ground = np.column_stack((east, north))
    index_x = np.searchsorted(np.unique(pixel[:, 0]), pixel[:, 0])
    index_y = np.searchsorted(np.unique(pixel[:, 1]), pixel[:, 1])
    hold = ((index_x + index_y) % 4 == 0) & keep
    model = LinearNDInterpolator(pixel[keep & ~hold], ground[keep & ~hold], rescale=True)
    error = np.linalg.norm(model(pixel[hold]) - ground[hold], axis=1)
    finite = error[np.isfinite(error)]
    if not finite.size:
        raise ValueError("Geolocation cross-check has no finite withheld points")
    inverse = LinearNDInterpolator(ground[keep], pixel[keep], rescale=True)
    new = inverse(np.asarray(list(centres.values())))
    if not np.isfinite(new).all():
        raise ValueError("Calibration/control windows extend outside annotation-supported interpolation")
    forward = LinearNDInterpolator(pixel[keep], ground[keep], rescale=True)
    local = {}
    for index, name in enumerate(centres):
        closest = np.argsort(np.linalg.norm(ground[keep] - centres[name], axis=1))[:3]
        nearest_ground = np.linalg.norm(ground[keep][closest] - centres[name], axis=1)
        reconstructed = forward(np.around(new[index]).reshape(1, 2)).ravel()
        local[name] = dict(centre_col_row=np.around(new[index], 3).tolist(),
                           rounded_centre_to_map_m=round(float(np.linalg.norm(reconstructed - centres[name])), 3),
                           nearest_three_used_ties_m=np.around(nearest_ground, 1).tolist())
    quantiles = np.quantile(finite, [.50, .95, 1.]).round(4).tolist()
    return dict(tie_count=int(keep.sum()), held_count=int(hold.sum()), held_finite_count=len(finite),
                held_global_median_p95_max_m=quantiles, locations=local)


def windows(tiff, pixel):
    col, row = np.rint(pixel).astype(int)
    radius = max(SIZE) // 2
    x = np.arange(col - radius, col + radius + 1)
    y = np.arange(row - radius, row + radius + 1)
    if np.min(x) < 0 or np.min(y) < 0 or np.max(x) >= tiff.imagewidth or np.max(y) >= tiff.imagelength:
        raise ValueError("Fixed window would extend outside same-pass image")
    rows, cols = np.meshgrid(y, x, indexing="ij")
    return rows, cols


def summaries(patch):
    half = patch.shape[0] // 2
    result = {}
    for width in SIZE:
        radius = width // 2
        values = patch[half-radius:half+radius+1, half-radius:half+radius+1].ravel()
        valid = values[values > 0]
        if len(valid) != width * width:
            raise ValueError("Unequal valid pixel support in matched window")
        result[str(width)] = dict(n=len(valid), median_dn=float(np.median(valid)), p90_dn=float(np.quantile(valid, .9)),
                                  max_dn=int(np.max(valid)))
    return result


def reads(geometry, centres):
    asset = GRD_S3 + "measurement/iw-vv.tiff"
    with GrdRanges(asset) as ranged, tifffile.TiffFile(ranged) as tif:
        page = tif.pages[0]
        if page.ndim != 2 or page.dtype != np.dtype("uint16") or not page.is_tiled:
            raise ValueError("E297 is not the expected native uint16 GRD TIFF")
        if list(page.shape) != geometry[1]["dims"]:
            raise ValueError("GRD annotation image dimensions do not agree with TIFF")
        raw_ties = np.asarray(page.tags[33922].value).reshape(-1, 6)
        tiff_ties = raw_ties[:, [0, 1, 3, 4, 5]]
        xml_ties = geometry[0]
        order1 = np.lexsort((tiff_ties[:, 0], tiff_ties[:, 1]))
        order2 = np.lexsort((xml_ties[:, 0], xml_ties[:, 1]))
        residual = np.max(np.abs(tiff_ties[order1] - xml_ties[order2]), axis=0)
        if np.max(residual[:2]) != 0 or np.max(residual[2:4]) > 1.e-6:
            raise ValueError("GRD annotation and TIFF tiepoint grids do not agree")
        models = {"near_zero_height": positions(xml_ties, centres, np.abs(xml_ties[:, 4]) <= 2.),
                  "all_ties": positions(xml_ties, centres, np.ones(len(xml_ties), dtype=bool))}
        tw, th = page.tilewidth, page.tilelength
        across = (page.imagewidth + tw - 1) // tw
        cache = {}
        requested = {}
        for model, details in models.items():
            for name, item in details["locations"].items():
                rows, cols = windows(page, item["centre_col_row"])
                patches = np.zeros(rows.shape, dtype=np.uint16)
                tiles = (rows // th) * across + cols // tw
                for raw_id in np.unique(tiles):
                    block_id = int(raw_id)
                    if block_id not in cache:
                        offset, length = page.dataoffsets[block_id], page.databytecounts[block_id]
                        blob = ranged.get(offset, length)
                        decoded, _, _ = page.decode(blob, block_id)
                        cache[block_id] = decoded[0, :, :, 0]
                        requested[str(block_id)] = dict(bytes=length, sha256=sha256(blob).hexdigest())
                    keep = tiles == block_id
                    patches[keep] = cache[block_id][rows[keep] % th, cols[keep] % tw]
                item["windows"] = summaries(patches)
        telemetry = dict(asset=asset, full_asset_bytes=ranged.size, etag=ranged.etag, transmitted_bytes=ranged.transferred,
                         byte_receipts=ranged.receipts, tiles=requested, tiff_annotation_tiepoints=len(xml_ties),
                         tiff_annotation_max_col_row_lon_lat_height_delta=residual.tolist())
        return models, telemetry


def contrasts(geometry, fixed, controls):
    for entry in geometry.values():
        values = entry["locations"]
        ranking = {}
        for site in fixed:
            measures = {}
            for size in SIZE:
                label = str(size)
                result = {}
                for stat in ("median_dn", "p90_dn", "max_dn"):
                    comparison = [values[name]["windows"][label][stat] for name in controls]
                    actual = values[site]["windows"][label][stat]
                    result[stat] = dict(rank=1 + sum(value > actual for value in comparison), candidates=1 + len(comparison),
                                        ties=sum(value == actual for value in comparison),
                                        control_median_dn=float(np.median(comparison)),
                                        against_control_median_db=round(20. * np.log10(actual / np.median(comparison)), 3))
                measures[label] = result
            ranking[site] = measures
        entry["relative_to_nine_sea_windows"] = ranking


def main():
    centres, fixed, controls, catalogue = get_centres()
    geometry = annotation()
    if abs((datetime.fromisoformat(geometry[1]["startTime"]) - datetime.fromisoformat(catalogue["date"]["Start"].removesuffix("Z"))).total_seconds()) >= 1:
        raise ValueError("Archived VV annotation does not match the catalogue start time")
    models, delivery = reads(geometry, centres)
    contrasts(models, fixed, controls)
    return dict(product=PRODUCT, geolocation=geometry[1], image_delivery=delivery,
                optical_anchor_source_sha256=sha256((HISTORICAL / "VISUAL_REVIEW.json").read_bytes()).hexdigest(),
                fixed_sites=fixed, control_sites=controls, primary_width_px=11, other_widths_px=[7, 17], models=models,
                support_roles=dict(fixed="historical jetty endpoint neighborhood", control="seaward comparison, vessel occupancy unknown"),
                raw_bytes_read=0, vessel_annotations=0, new_formally_scored_scenes=0)


if __name__ == "__main__":
    result = main()
    (HERE / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, item in result["models"].items():
        print(key, item["held_global_median_p95_max_m"],
              {site: measures["11"] for site, measures in item["relative_to_nine_sea_windows"].items()})

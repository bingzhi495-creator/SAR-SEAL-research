"""Measure paired same-capture E297 VV/VH GRD statistics at public fixed neighborhoods."""
from datetime import datetime
from hashlib import sha256
import ast
import importlib.util
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pyproj import Transformer
import tifffile


HERE = Path(__file__).resolve().parent
VV_DIR = HERE.parent / "annaba_473c_grd_fixed_check"
HISTORY = HERE.parent / "annaba_473c_historical_fixed_reference"
NATIVE = HERE.parent / "annaba_473c_native_jetty_controls"
spec = importlib.util.spec_from_file_location("annaba_prequalified_vv", VV_DIR / "measure.py")
vv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vv)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def vh_annotation(catalogue):
    body, receipt = vv.public(vv.GRD_S3 + "annotation/iw-vh.xml", cap=2_100_000)
    root = ElementTree.fromstring(body)
    header = root.find("adsHeader")
    fields = ("missionId", "productType", "mode", "absoluteOrbitNumber", "missionDataTakeId", "polarisation")
    ids = {key: header.findtext(key) for key in fields}
    if tuple(ids.values()) != ("S1B", "GRD", "IW", "22237", str(int("02A342", 16)), "VH"):
        raise ValueError(f"Unexpected Sentinel VH annotation identity {ids}")
    frame = root.find("imageAnnotation/imageInformation")
    spacing = [float(frame.findtext(name)) for name in ("rangePixelSpacing", "azimuthPixelSpacing")]
    dims = [int(frame.findtext(name)) for name in ("numberOfLines", "numberOfSamples")]
    tags = ("pixel", "line", "longitude", "latitude", "height")
    grid = root.find("geolocationGrid/geolocationGridPointList")
    arrays = np.asarray([[float(node.findtext(tag)) for tag in tags] for node in grid])
    if int(grid.attrib["count"]) != len(arrays):
        raise ValueError("Image annotation tiepoint count disagrees with its header")
    timing = {key: header.findtext(key) for key in ("startTime", "stopTime")}
    for source, catalog in (("startTime", "Start"), ("stopTime", "End")):
        difference = datetime.fromisoformat(timing[source]) - datetime.fromisoformat(catalogue["date"][catalog].removesuffix("Z"))
        if abs(difference.total_seconds()) > .001:
            raise ValueError("Archived VH does not match the catalogue capture time")
    return arrays, dict(**ids, **timing, dims=dims, nominal_pixel_spacing_m=spacing, evidence=receipt)


def compare_stable_locations(centres):
    # Replay solely the previously published geographic computation. The native
    # study module has waveform dependencies and is deliberately not imported.
    path = NATIVE / "study.py"
    program = path.read_text(encoding="utf-8")
    syntax = ast.parse(program)
    geometry, = [node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name == "locations"]
    clean = compile(ast.Module(body=[geometry], type_ignores=[]), str(path), "exec")
    namespace = dict(json=json, HISTORY=HISTORY, np=np, Transformer=Transformer)
    exec(clean, namespace)
    native_lonlat = namespace["locations"]()
    native_utm = np.column_stack(vv.WGS_TO_UTM.transform(native_lonlat[:, 0], native_lonlat[:, 1]))
    euclidean = np.linalg.norm(native_utm - np.asarray(list(centres.values())), axis=1)
    if len(euclidean) != 11 or float(euclidean.max()) > .01:
        raise ValueError("Focused centres do not match native study geometric centres")
    return dict(geometry_code_sha256=sha(path), order=list(centres), point_count=len(euclidean),
                max_utm32_round_trip_distance_m=round(float(euclidean.max()), 8),
                public_geometry_only=True, waveform_bytes_read=0)


def verify_annotation_grid(page, ties):
    raster_ties = np.asarray(page.tags[33922].value).reshape(-1, 6)[:, [0, 1, 3, 4, 5]]
    order1 = np.lexsort((raster_ties[:, 0], raster_ties[:, 1]))
    order2 = np.lexsort((ties[:, 0], ties[:, 1]))
    residual = np.max(np.abs(raster_ties[order1] - ties[order2]), axis=0)
    if np.max(residual[:2]) != 0 or np.max(residual[2:4]) > 1.e-6:
        raise ValueError("VH annotation and TIFF tiepoint grids do not agree")
    return residual.tolist()


def vh_windows(ties, centres, geom, prior):
    models = {"near_zero_height": vv.positions(ties, centres, np.abs(ties[:, 4]) <= 2.),
              "all_ties": vv.positions(ties, centres, np.ones(len(ties), dtype=bool))}
    exact = {model: [] for model in models}
    shift = {model: [] for model in models}
    asset = vv.GRD_S3 + "measurement/iw-vh.tiff"
    with vv.GrdRanges(asset) as ranged, tifffile.TiffFile(ranged) as tif:
        page = tif.pages[0]
        if page.ndim != 2 or page.dtype != np.dtype("uint16") or not page.is_tiled:
            raise ValueError("E297 is not the expected VH uint16 tiled TIFF")
        if list(page.shape) != geom["dims"] or geom["dims"] != prior["geolocation"]["dims"]:
            raise ValueError("VV/VH/annotation image dimensions disagree")
        errors = verify_annotation_grid(page, ties)
        tw, th = page.tilewidth, page.tilelength
        across = (page.imagewidth + tw - 1) // tw
        decoded_tiles = {}
        tile_receipts = {}
        for model, details in models.items():
            for label, item in details["locations"].items():
                item_vv = prior["models"][model]["locations"][label]
                vh_centre = np.asarray(item["centre_col_row"])
                vv_centre = np.asarray(item_vv["centre_col_row"])
                shift[model].append(float(np.linalg.norm(vh_centre - vv_centre)))
                same = bool(np.array_equal(np.rint(vh_centre), np.rint(vv_centre)))
                exact[model].append(label if same else None)
                if not same:
                    raise ValueError(f"Unequal co-polar/cross-polar pixel supports on {model} {label}")
                rows, cols = vv.windows(page, vh_centre)
                block_indices = (rows // th) * across + cols // tw
                patch = np.zeros(rows.shape, dtype=np.uint16)
                for key in np.unique(block_indices):
                    number = int(key)
                    if number not in decoded_tiles:
                        blob = ranged.get(page.dataoffsets[number], page.databytecounts[number])
                        decoded, _, _ = page.decode(blob, number)
                        decoded_tiles[number] = decoded[0, :, :, 0]
                        tile_receipts[str(number)] = dict(bytes=len(blob), sha256=sha256(blob).hexdigest())
                    keep = block_indices == number
                    patch[keep] = decoded_tiles[number][rows[keep] % th, cols[keep] % tw]
                item["windows"] = vv.summaries(patch)
                for width, stats in item["windows"].items():
                    if stats["n"] != item_vv["windows"][width]["n"]:
                        raise ValueError("Unequal positive-DN mask support across polarizations")
        telemetry = dict(asset=asset, full_asset_bytes=ranged.size, etag=ranged.etag, transmitted_bytes=ranged.transferred,
                         byte_receipts=ranged.receipts, tiles=tile_receipts, tiff_annotation_tiepoints=len(ties),
                         tiff_annotation_max_col_row_lon_lat_height_delta=errors)
    same_grid = {model: dict(matched_rounded_centres=len(centres), max_vh_minus_vv_centre_distance_px=round(max(shifts), 5),
                            matching_labels=exact[model], fully_positive_masks_both_channels=True)
                 for model, shifts in shift.items()}
    return models, telemetry, same_grid


def differences(vh, prior):
    output = {}
    for model, branch in vh.items():
        output[model] = {}
        for site, windows in branch["relative_to_nine_sea_windows"].items():
            output[model][site] = {}
            for width, values in windows.items():
                for stat, scores in values.items():
                    reference = prior["models"][model]["relative_to_nine_sea_windows"][site][width][stat]
                    polar = output[model][site].setdefault(width, {})
                    polar[stat] = dict(vv_rank=reference["rank"], vh_rank=scores["rank"],
                        vv_against_own_controls_db=reference["against_control_median_db"],
                        vh_against_own_controls_db=scores["against_control_median_db"],
                        vh_minus_vv_relative_contrast_db=round(scores["against_control_median_db"] - reference["against_control_median_db"], 3))
    return output


def main():
    centres, fixed, controls, catalogue = vv.get_centres()
    prior_path = VV_DIR / "receipt.json"
    prior = vv.read_json(prior_path)
    if prior["product"] != vv.PRODUCT or prior["fixed_sites"] != fixed or prior["control_sites"] != controls:
        raise ValueError("Previous VV receipt does not correspond to the locked coordinate/model design")
    ties, geom = vh_annotation(catalogue)
    native = compare_stable_locations(centres)
    models, receipt, same_grid = vh_windows(ties, centres, geom, prior)
    vv.contrasts(models, fixed, controls)
    comparison = differences(models, prior)
    return dict(product=vv.PRODUCT, vv_public_receipt_sha256=sha(prior_path), historical_visual_sha256=sha(HISTORY / "VISUAL_REVIEW.json"),
                native_study_pure_geometry_check=native, matched_geographic_and_pixel_support=same_grid,
                vh_annotation=geom, vh_image_delivery=receipt, vh=models, paired=comparison,
                raw_bytes_read=0, vessel_annotations=0, new_formally_scored_scenes=0)


if __name__ == "__main__":
    result = main()
    (HERE / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for model, measurements in result["paired"].items():
        print(model, {key: values["11"] for key, values in measurements.items()})

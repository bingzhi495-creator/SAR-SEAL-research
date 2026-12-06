"""Build a fixed water-only blind display from bounded Sentinel-1 COG ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
import requests
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
import tifffile
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
BASE = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/10/26/IW/DV/"
PRODUCT = "S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D"
GRD = f"{BASE}{PRODUCT}/"
RAW = "S1A_IW_RAW__0SDV_20241026T050838_20241026T050910_056269_06E3F0_44A7.SAFE"
ADJACENT = "S1A_IW_GRDH_1SDV_20241026T050816_20241026T050841_056269_06E3F0_E717"
POLS = ("vv", "vh")
PREFIX = 1 << 20
TILE_LIMIT = 4 << 20
MEASUREMENT_LIMIT = 160 << 20
TO_LONLAT = Transformer.from_crs(6933, 4326, always_xy=True)
GRAY = 26
PERCENTILES = (2, 99.8)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def save(path, value):
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.write_text(content, encoding="utf8")


def read(path, cap, start=None, purpose="metadata"):
    headers = {"Accept-Encoding": "identity"}
    params = {"blind103d": purpose}
    if start is not None:
        stop = start + cap - 1
        headers["Range"] = f"bytes={start}-{stop}"
        params["span"] = f"{start}-{stop}"
    for attempt in range(2):
        try:
            with requests.get(GRD + path, params=params, headers=headers, timeout=(8, 22),
                              auth=lambda request: request, stream=True) as response:
                status = response.status_code
                interval = response.headers.get("Content-Range")
                size = response.headers.get("Content-Length")
                if start is None:
                    require(status == 200 and (size is None or int(size) <= cap),
                            f"Unusable public metadata response ({status}) for {path}")
                else:
                    require(status == 206 and bool(re.fullmatch(f"bytes {start}-{stop}/[0-9]+", interval or "")),
                            f"Unusable exact public byte response ({status}) for {path}")
                data = response.raw.read(cap + 1, decode_content=False)
            break
        except (requests.RequestException, OSError):
            if attempt:
                raise RuntimeError(f"Bounded public read failed: {path}") from None
    require(len(data) <= cap and (start is None or len(data) == cap), "Public response length differs")
    return data, dict(path=path, bytes=len(data), status=status, content_range=interval, sha256=digest(data))


def xml(raw):
    root = ET.fromstring(raw)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def check_manifest():
    raw, receipt = read("manifest.safe", 32_768)
    root = xml(raw)
    lineage = {value.get("role"): value.get("name").rsplit("/", 1)[-1]
               for value in root.findall(".//resource")}
    parent = lineage.get("Level-0 Product", "")
    if PRODUCT == ADJACENT:
        require(bool(re.fullmatch(r"S1A_IW_RAW__0SDV_.*_056269_06E3F0_.*\.SAFE", parent)),
                "The E717 manifest does not match the fixed datatake")
    else:
        require(parent == RAW, "The 103D manifest does not name native 44A7")
    return receipt, parent


class Geolocation:
    def __init__(self, pol):
        raw, self.proof = read(f"annotation/iw-{pol}.xml", 3_500_000)
        annotation = xml(raw)
        fixed = {"missionId": "S1A", "polarisation": pol.upper(), "absoluteOrbitNumber": "56269",
                 "missionDataTakeId": str(int("06E3F0", 16))}
        require(all(annotation.findtext(f"adsHeader/{key}") == value for key, value in fixed.items()),
                "Annotation legacy identity differs")
        self.dimensions = tuple(int(annotation.findtext(f".//imageInformation/{key}"))
                                for key in ("numberOfLines", "numberOfSamples"))
        grid = np.array(sorted(tuple(float(element.findtext(key))
                                     for key in ("line", "pixel", "longitude", "latitude"))
                               for element in annotation.iter("geolocationGridPoint")))
        rows, cols = (np.unique(grid[:, dim]) for dim in range(2))
        self.shape = len(rows), len(cols)
        require(len(grid) == np.prod(self.shape), "Annotation control points lack a rectangular lattice")
        self.to_ground = RegularGridInterpolator((rows, cols), grid[:, 2:].reshape(*self.shape, 2),
                                                 bounds_error=False, fill_value=np.nan)
        self.to_image = LinearNDInterpolator(grid[:, 2:], grid[:, :2])

    def points(self, ground):
        positions = self.to_image(ground)
        keep = np.isfinite(positions).all(axis=1)
        values = positions[keep]
        target = ground[keep]
        for _ in range(4):
            residual = self.to_ground(values) - target
            row_gradient = (self.to_ground(values + [.2, 0]) - self.to_ground(values - [.2, 0])) / .4
            col_gradient = (self.to_ground(values + [0, .2]) - self.to_ground(values - [0, .2])) / .4
            matrix = np.stack((row_gradient, col_gradient), axis=-1)
            values -= np.linalg.solve(matrix, residual[..., None])[..., 0]
        error = np.max(abs(self.to_ground(values) - target), axis=1, initial=0)
        retained = np.isfinite(values).all(axis=1) & (error < 1e-6)
        positions[keep] = np.where(retained[:, None], values, np.nan)
        return positions


class Raster:
    def __init__(self, pol, dimensions):
        self.pol = pol
        self.path = f"measurement/iw-{pol}.tiff"
        header, self.metadata = read(self.path, PREFIX, start=0, purpose=f"header-{pol}")
        self.total = int(self.metadata["content_range"].rsplit("/", 1)[1])
        self.tiff = tifffile.TiffFile(BytesIO(header))
        page = self.tiff.pages[0]
        require(page.shape == dimensions and page.is_tiled and page.dtype.name == "uint16"
                and int(page.compression) == 8, "Unregistered full-resolution TIFF layout")
        self.shape = page.shape
        self.tile = page.tilelength, page.tilewidth
        self.across = (self.shape[1] + self.tile[1] - 1) // self.tile[1]
        self.offsets = page.dataoffsets
        self.sizes = page.databytecounts
        self.decoder = page.decode
        self.cache = {}

    def native_samples(self, positions):
        good = np.isfinite(positions).all(axis=1)
        rows, cols = np.rint(positions[good]).astype(int).T
        inside = (rows >= 0) & (rows < self.shape[0]) & (cols >= 0) & (cols < self.shape[1])
        rows, cols = rows[inside], cols[inside]
        indices = np.flatnonzero(good)[inside]
        tiles = (rows // self.tile[0]) * self.across + cols // self.tile[1]
        return indices, rows % self.tile[0], cols % self.tile[1], tiles

    def load(self, tile):
        count = self.sizes[tile]
        offset = self.offsets[tile]
        require(0 < count <= TILE_LIMIT and offset + count <= self.total, "TIFF tile exceeds a registered bound")
        raw, proof = read(self.path, count, start=offset, purpose=f"{self.pol}-tile")
        require(int(proof["content_range"].rsplit("/", 1)[1]) == self.total,
                "TIFF full object length changed during transfer")
        decoded = self.decoder(raw, tile)[0]
        require(decoded.shape == (1, *self.tile, 1), "TIFF decoded tile has unexpected axes")
        return tile, decoded[0, :, :, 0], proof

    def values(self, positions):
        indices, rows, cols, tiles = self.native_samples(positions)
        samples = np.zeros(len(positions), dtype=np.uint16)
        for tile in np.unique(tiles):
            use = tiles == tile
            samples[indices[use]] = self.cache[tile][rows[use], cols[use]]
        return samples


def ground_points(geometry, tile):
    size = geometry["cell_size_m"]
    cells = geometry["cells_per_lattice_side"]
    scale = geometry["pixels_per_cell_side"]
    size_m = size * cells
    axis = (np.arange(cells * scale) + .5) * size / scale
    x, y = np.meshgrid(tile["grid_x"] * size_m + axis,
                       (tile["grid_y"] + 1) * size_m - axis)
    geographic = np.column_stack(TO_LONLAT.transform(x.ravel(), y.ravel()))
    wet = np.zeros((cells, cells), bool)
    for i, j in tile["local_cells"]:
        wet[cells - j - 1, i] = True
    wet = wet.repeat(scale, axis=0).repeat(scale, axis=1)
    return geographic[wet.ravel()], wet


def rendered(channel, bounds):
    active = np.isfinite(channel)
    value = np.full(channel.shape, GRAY, dtype=np.uint8)
    low, high = bounds
    normalized = np.clip((channel[active] - low) / max(high - low, 1e-9), 0, 1)
    value[active] = np.rint(10 + 245 * normalized).astype(np.uint8)
    return value


def scan(geometry, pols):
    tiles = geometry["lattice_tiles"]
    plans = []
    needed = {pol: set() for pol in POLS}
    for tile in tiles:
        ground, wet = ground_points(geometry, tile)
        positions = {pol: loc.points(ground) for pol, (loc, _) in pols.items()}
        for pol, (_, raster) in pols.items():
            needed[pol].update(raster.native_samples(positions[pol])[-1].tolist())
        plans.append((wet, positions))
    return plans, needed


def measure(lock, needed, pols):
    received = {pol: [] for pol in POLS}
    with ThreadPoolExecutor(max_workers=7) as pool:
        pending = [(pol, pool.submit(pols[pol][1].load, tile))
                   for pol in POLS for tile in sorted(needed[pol])]
        for pol, future in pending:
            tile, image, proof = future.result()
            pols[pol][1].cache[tile] = image
            received[pol].append(proof)
    require(sum(item["bytes"] for band in received.values() for item in band) == lock["planned_byte_count"],
            "Impacted measurement scope differs from the read lock")
    return received


def log_dn(values):
    out = np.full(values.shape, np.nan, dtype=np.float32)
    np.log10(values, out=out, where=values > 0, dtype=np.float32)
    out *= 20
    return out


def imprint(display, image, xy):
    display.paste(Image.fromarray(image), xy)


def render(tiles, per_tile, outputs):
    bounds = {pol: np.nanpercentile(np.concatenate([tile[pol].ravel() for tile in per_tile]), PERCENTILES)
              for pol in POLS}
    tile_size = per_tile[0]["vv"].shape[0]
    thumb = 120
    cols = 8
    rows = (len(tiles) + cols - 1) // cols
    overview = Image.new("L", (cols * (thumb + 12), rows * (thumb + 24)), color=16)
    overview_text = ImageDraw.Draw(overview)
    manifest = []
    for i, (tile, item) in enumerate(zip(tiles, per_tile, strict=True)):
        image = Image.new("L", (2 * tile_size + 16, 2 * (tile_size + 19) + 8), color=16)
        draw = ImageDraw.Draw(image)
        for j, pol in enumerate(POLS):
            current = item[pol]
            for k, option in enumerate(("whole area", "local")):
                scale = bounds[pol]
                if k == 1 and np.isfinite(current).any():
                    scale = np.nanpercentile(current, PERCENTILES)
                pixels = rendered(current, scale)
                x, y = 8 + k * tile_size, 8 + j * (tile_size + 19)
                draw.text((x + 4, y), f"{tile['key']}  {pol.upper()}  {option}", fill=235)
                imprint(image, pixels, (x, y + 16))
                if j == k == 0:
                    thumb_xy = (i % cols) * (thumb + 12) + 6, (i // cols) * (thumb + 24) + 18
                    thumbnail = Image.fromarray(pixels).resize((thumb, thumb), resample=Image.Resampling.BOX)
                    overview.paste(thumbnail, thumb_xy)
                    overview_text.text((thumb_xy[0], thumb_xy[1] - 14), tile["key"], fill=235)
        fname = f"{tile['key']}.png"
        image.save(outputs / fname, optimize=True)
        manifest.append(dict(key=tile["key"], width=image.width, height=image.height,
                             declared_water_pixels=int(item["water"].sum()),
                             joint_valid_pixels=int(item["joint_valid"].sum()),
                             vv_valid_pixels=int(np.isfinite(item["vv"]).sum()),
                             vh_valid_pixels=int(np.isfinite(item["vh"]).sum()),
                             display_sha256=digest((outputs / fname).read_bytes())))
    overview.save(outputs / "overview_vv.png", optimize=True)
    return manifest, {pol: list(map(float, v)) for pol, v in bounds.items()}


def run(input_path, destination, role):
    geometry = json.loads(input_path.read_bytes())
    expected_protocol = digest((HERE / "PROTOCOL_ZH.md").read_bytes())
    require(geometry["plan_sha256"] == expected_protocol and geometry["registered_cells"] == 9673
            and not any(geometry[key] for key in ("ais_read", "rd_alarms_read", "raw_echo_read")),
            "Input geometry differs from registered blind plan")
    manifest, parent = check_manifest()
    with ThreadPoolExecutor(max_workers=2) as pool:
        locations = dict(zip(POLS, pool.map(Geolocation, POLS), strict=True))
        bands = dict(zip(POLS, pool.map(lambda pol: Raster(pol, locations[pol].dimensions), POLS), strict=True))
    pols = {pol: (locations[pol], bands[pol]) for pol in POLS}
    plans, needed = scan(geometry, pols)
    size = sum(bands[pol].sizes[tile] for pol in POLS for tile in needed[pol])
    lock = dict(protocol_sha256=expected_protocol, geometry_sha256=digest(input_path.read_bytes()),
                product=PRODUCT, native_product=parent, geometry_source=geometry["source_geometry"],
                area_km2=geometry["registered_area_km2"], registered_cells=geometry["registered_cells"],
                planned_lattice_tiles=len(plans), planned_byte_count=size, max_measurement_bytes=MEASUREMENT_LIMIT,
                by_pol={p: dict(original_shape=bands[p].shape, tiff_metadata=bands[p].metadata,
                                annotation=locations[p].proof, planned_source_tiles=len(needed[p]),
                                annotation_grid_shape=locations[p].shape) for p in POLS},
                manifest=manifest, ais_read=False, rd_alarms_read=False, raw_echo_read=False)
    lock_path = HERE / (f"{role}_lock.json" if role else "lock.json")
    if role:
        lock["adjacent_protocol_sha256"] = digest((HERE / "ADJACENT_PROTOCOL_ZH.md").read_bytes())
    save(lock_path, lock)
    print(f"Fixed {len(plans)} panels with {size} compressed source bytes", flush=True)
    require(size <= MEASUREMENT_LIMIT, "Fixed full-coverage plan exceeds measurement budget")
    received = measure(lock, needed, pols)
    per_tile = []
    for wet, positions in plans:
        panel = {}
        for pol in POLS:
            pixel = np.zeros(wet.shape, np.uint16)
            pixel[wet] = bands[pol].values(positions[pol])
            panel[pol] = log_dn(pixel)
        valid = np.isfinite(panel["vv"]) & np.isfinite(panel["vh"])
        per_tile.append(dict(water=wet, joint_valid=valid, **panel))
    destination.mkdir(parents=False, exist_ok=False)
    manifest, bounds = render(geometry["lattice_tiles"], per_tile, destination)
    area_px = (geometry["cell_size_m"] / geometry["pixels_per_cell_side"])**2 / 1e6
    denominator = sum(item["declared_water_pixels"] for item in manifest)
    population = {pol: sum(item[f"{pol}_valid_pixels"] for item in manifest) for pol in POLS}
    joint = sum(item["joint_valid_pixels"] for item in manifest)
    require(denominator == geometry["registered_cells"] * geometry["pixels_per_cell_side"]**2,
            "Output lattice duplicates or misses registered cells")
    path = HERE / (f"{role}_coverage.json" if role else "coverage.json")
    save(path, dict(
        lock_sha256=digest(lock_path.read_bytes()), mosaic_crs="EPSG:6933",
        lattice_month="2024-10", lattice_tile_side_m=4000, output_pixel_m=12.5,
        source_pixel_selection="nearest source pixel from interpolated annotation grid",
        requested_water_pixels=denominator, read_water_pixels_by_pol=population,
        joint_valid_water_pixels=joint, joint_valid_area_km2=round(area_px * joint, 8),
        joint_coverage_percent=round(100 * joint / denominator, 8),
        released_images=False, preview_panels=len(manifest), preview_panel_metadata=manifest,
        global_db_display_percentiles=bounds, percentile_limits=PERCENTILES,
        source_measurement_tiles={pol: len(items) for pol, items in received.items()},
        source_measurement_bytes={pol: sum(item["bytes"] for item in items) for pol, items in received.items()},
        source_measurement_sha256={pol: digest("".join(item["sha256"] for item in items).encode())
                                   for pol, items in received.items()},
        review_has_started=False, verified_vessel_truth_count=0, formal_confirmation_scored=False))
    print(dict(panels=len(manifest), total_water_pixels=denominator, joint_water_pixels=joint), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_geometry", type=Path)
    parser.add_argument("local_only_previews", type=Path)
    parser.add_argument("--upstream-e717", action="store_true")
    args = parser.parse_args()
    require(not args.local_only_previews.exists(), "Select a fresh ordinary preview path")
    role = ""
    if args.upstream_e717:
        PRODUCT = ADJACENT
        GRD = f"{BASE}{PRODUCT}/"
        role = "e717"
    run(args.prepared_geometry, args.local_only_previews, role)

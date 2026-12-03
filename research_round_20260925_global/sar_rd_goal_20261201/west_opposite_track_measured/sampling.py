"""Preflight and execute exact public VH GRD interval plans without staging rasters."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_tile_recovery"))
from halo import HaloGRD, STENCIL, ground_pixels
from raster import PRODUCT_ID, ordinary_file, public_asset
from raster_fast import Interval, WORKERS, fetch_range

MIB = 1 << 20
DEFAULT_PER_ASSET_CAP = 112 * MIB
DEFAULT_TOTAL_CAP = 512 * MIB
MAX_ASSET_CAP = 256 * MIB
ORBIT_OFFSETS = {"S1A": 73, "S1B": 27}


def product_identity(product):
    if not isinstance(product, str) or PRODUCT_ID.fullmatch(product) is None:
        raise ValueError("Expected exact public Sentinel-1A/B IW dual-pol GRDH identifier")
    mission, _, _, _, start, _, orbit, _, _ = product.split("_")
    absolute = int(orbit)
    relative = (absolute - ORBIT_OFFSETS[mission]) % 175 + 1
    return mission, start[:8], absolute, relative


def validate_asset(asset):
    product = asset["product"]
    _, date, _, relative = product_identity(product)
    direction = str(asset["flight_direction"]).upper()
    if direction not in {"ASCENDING", "DESCENDING"}:
        raise ValueError("Public flight direction is missing or invalid")
    if str(asset["date"]).replace("-", "") != date or int(asset["relative_orbit"]) != relative:
        raise ValueError("Catalogue date or relative orbit disagrees with product identifier")
    measurement = public_asset(asset["measurement"], product, "measurement/iw-vh.tiff")
    annotation = public_asset(asset["annotation"], product, "annotation/iw-vh.xml")
    if measurement.rsplit("/measurement/",1)[0] != annotation.rsplit("/annotation/",1)[0]:
        raise ValueError("VH image and annotation must use exactly the same product prefix")
    return dict(product=product, date=date, relative_orbit=relative,
                flight_direction=direction, measurement=measurement, annotation=annotation)


def overpass_key(asset):
    mission, _, absolute, _ = product_identity(asset["product"])
    datatake = asset["product"].split("_")[-2]
    return asset["date"], asset["flight_direction"], mission, absolute, datatake


def verify_single_overpass(assets):
    if len({overpass_key(a) for a in assets}) != 1 or len({a["product"] for a in assets}) != len(assets):
        raise ValueError("A mosaic needs distinct slices from exactly one UTC date, data take and orbit")


def verify_annotation(asset, payload):
    xml = ET.fromstring(payload)
    mission, date, absolute, _ = product_identity(asset["product"])
    found = (xml.findtext(".//adsHeader/missionId"),
             (xml.findtext(".//adsHeader/startTime") or "")[:10].replace("-", ""),
             int(xml.findtext(".//adsHeader/absoluteOrbitNumber") or "-1"),
             (xml.findtext(".//productInformation/pass") or "").upper(),
             xml.findtext(".//adsHeader/polarisation"))
    if found != (mission, date, absolute, asset["flight_direction"], "VH"):
        raise ValueError("VH annotation identity disagrees with the registered public asset")
    heading = float(xml.findtext(".//productInformation/platformHeading"))
    raw = np.asarray(sorted(
        (int(p.findtext("line")), int(p.findtext("pixel")), float(p.findtext("incidenceAngle")))
        for p in xml.findall(".//geolocationGridPoint")
    ))
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all() or not np.isfinite(heading):
        raise ValueError("Missing official GRD heading or incidence grid")
    return raw, heading


def required_keys(reader, samples):
    _, y, x = samples.T
    ty, tx = y % reader.tile_height, x % reader.tile_width
    seam = (ty == 0) | (ty == reader.tile_height - 1) | (tx == 0) | (tx == reader.tile_width - 1)
    middle = (y // reader.tile_height) * reader.tile_cols + x // reader.tile_width
    rows, cols = y[seam,None] + STENCIL[:,0], x[seam,None] + STENCIL[:,1]
    halo = (rows // reader.tile_height) * reader.tile_cols + cols // reader.tile_width
    return tuple(int(k) for k in np.unique(np.r_[middle,halo.ravel()]))


@dataclass(frozen=True)
class TileInventory:
    keys: tuple
    cache: tuple
    remote: tuple
    empty: int

    @property
    def bytes(self):
        return sum(r.size for r in self.remote)

    def public_record(self, full_intervals=False):
        intervals = [[r.tile,r.start,r.size] for r in self.remote]
        stamp = sha256(json.dumps(intervals,separators=(",", ":")).encode("ascii")).hexdigest()
        info = dict(required_tiles=len(self.keys), local_tiles=len(self.cache),
                    empty_declared_tiles=self.empty, missing_tiles=len(self.remote),
                    missing_declared_bytes=self.bytes, range_sha256=stamp)
        if full_intervals:
            info["intervals_tile_start_count"] = intervals
        return info


class PlannedVH(HaloGRD):
    """Reuse native sampling but make the exact COG range plan immutable at execution."""

    def __init__(self, asset, zone, archive, max_network_bytes, network):
        self.asset = asset
        self.inventory = None
        super().__init__(asset["product"], asset["measurement"], asset["annotation"], zone, archive,
                         fetch=network, max_network_bytes=max_network_bytes)
        grid, self.heading = self._angles
        storage_xy = np.column_stack((np.repeat(self.geometry.rows,len(self.geometry.cols)),
                                     np.tile(self.geometry.cols,len(self.geometry.rows))))
        if not np.array_equal(storage_xy,grid[:,:2]):
            raise ValueError("Incidence and geolocation grids are not identical")
        self.incidence = RegularGridInterpolator((self.geometry.rows,self.geometry.cols),
            grid[:,2].reshape(len(self.geometry.rows),len(self.geometry.cols)), bounds_error=False)
        del self._angles

    def _metadata(self, name, url, limit, start=None):
        data = super()._metadata(name, url, limit, start)
        if name == "vh.xml":
            self._angles = verify_annotation(self.asset, data)
            self.annotation_sha256 = sha256(data).hexdigest()
        elif name == "tiff_head.bin":
            self.header_sha256 = sha256(data).hexdigest()
        return data

    def inventory_for(self, points):
        samples = ground_pixels(self, points)
        keys = required_keys(self,samples)
        local, remote, empty = [], [], 0
        for key in keys:
            size = self.page.databytecounts[key]
            if size <= 0:
                empty += 1
                continue
            offset = self.page.dataoffsets[key]
            if offset <= 0:
                raise ValueError("Invalid public COG tile offset")
            span = Interval(key,offset,size)
            local_file = ordinary_file(self.folder / f"{key}.deflate")
            if local_file:
                if local_file.stat().st_size != size:
                    raise ValueError("Local ordinary tile size disagrees with the COG directory")
                local.append((span,local_file))
            else:
                remote.append(span)
        rows = samples[:,1:]
        incidence = self.incidence(rows)
        angles = np.quantile(incidence,[.05,.5,.95]).tolist() if len(incidence) else None
        return TileInventory(keys,tuple(local),tuple(remote),empty), samples[:,0], angles

    def decoded_tiles(self, keys):
        inventory = self.inventory
        if inventory is None or tuple(keys) != inventory.keys:
            raise ValueError("Measured pixels diverged from the frozen COG manifest")
        if self.fetch and self.network_bytes + inventory.bytes > self.max_network_bytes:
            raise ValueError("Public sampling would exceed its preapproved image cap")
        initial = self.network_bytes
        for span,file in inventory.cache:
            local = ordinary_file(file)
            if local is None:
                raise FileNotFoundError("Preplanned ordinary tile disappeared")
            contents = local.read_bytes()
            if len(contents) != span.size:
                raise OSError("Preplanned ordinary tile changed size")
            self.local_tiles += 1
            yield span.tile, self.page.decode(contents,span.tile)[0][0,:,:,0]
        if self.fetch and inventory.remote:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for start in range(0,len(inventory.remote),WORKERS):
                    batch = inventory.remote[start:start+WORKERS]
                    jobs = [pool.submit(fetch_range,self.measurement,span) for span in batch]
                    for span,job in zip(batch,jobs,strict=True):
                        encoded,count = job.result()
                        self.network_bytes += count
                        if encoded is None:
                            self.network_failures += 1
                            continue
                        self.network_tiles += 1
                        yield span.tile, self.page.decode(encoded,span.tile)[0][0,:,:,0]
        allowed = inventory.bytes if self.fetch else 0
        assert self.network_bytes <= initial + allowed
        self.receipt = dict(**inventory.public_record(), metadata_network_bytes=initial,
                            requested_tile_bytes=allowed, network_bytes=self.network_bytes,
                            network_tiles=self.network_tiles, network_failures=self.network_failures,
                            unrequested_missing_tiles=0 if self.fetch else len(inventory.remote))
        # Replace the preflight count by the exact completed count as for other receipts.
        self.receipt["local_tiles"] = self.local_tiles


@dataclass
class SamplingPlan:
    readers: tuple
    points: np.ndarray
    inventories: tuple
    geometry: tuple
    total_cap: int
    per_asset_cap: int
    metadata_bytes: int
    expected_range_bytes: int
    fits: bool
    used: bool = False

    def report(self, full_intervals=False):
        records = []
        for reader, inventory, (eligible, incidence) in zip(self.readers,self.inventories,self.geometry,strict=True):
            records.append(dict(**reader.asset, **inventory.public_record(full_intervals),
                               geometric_points=len(eligible), incidence_angle_deg_q05_q50_q95=incidence,
                               official_platform_heading_deg=reader.heading,
                               vh_annotation_sha256=reader.annotation_sha256,
                               tiff_first_directory_sha256=reader.header_sha256))
        flat = np.zeros(self.points.size//2,bool)
        for ids,_ in self.geometry:
            flat[ids] = True
        return dict(assets=records, total_points=int(flat.size), union_geometric_points=int(flat.sum()),
                    metadata_network_bytes=self.metadata_bytes, expected_range_bytes=self.expected_range_bytes,
                    exact_network_upper_bytes=self.metadata_bytes+self.expected_range_bytes,
                    per_asset_cap=self.per_asset_cap, total_cap=self.total_cap, fits=self.fits)


def open_assets(assets, archive, zone, *, per_asset_cap=DEFAULT_PER_ASSET_CAP,
                total_cap=DEFAULT_TOTAL_CAP, network=True):
    checked = tuple(validate_asset(asset) for asset in assets)
    if not checked or len({a["product"] for a in checked}) != len(checked):
        raise ValueError("Provide a nonempty list of distinct declared public slices")
    if not 0 <= per_asset_cap <= MAX_ASSET_CAP or total_cap < 0:
        raise ValueError("Invalid assessment cap")
    readers = []
    used = 0
    for asset in checked:
        reader = PlannedVH(asset,zone,archive,min(total_cap-used,per_asset_cap),network)
        used += reader.network_bytes
        readers.append(reader)
    return tuple(readers)


def plan_open(readers, points, *, per_asset_cap=DEFAULT_PER_ASSET_CAP, total_cap=DEFAULT_TOTAL_CAP):
    """Construct the exact upfront plan for ordered slices in a single overpass."""
    readers = tuple(readers)
    verify_single_overpass(tuple(reader.asset for reader in readers))
    if any(reader._used for reader in readers):
        raise ValueError("Use fresh readers for a new radiometric measurement")
    if not 0 <= per_asset_cap <= MAX_ASSET_CAP or total_cap < 0:
        raise ValueError("Invalid assessment cap")
    points = np.array(points,dtype=float,copy=True)
    if points.ndim == 0 or points.shape[-1] != 2:
        raise ValueError("Use northern UTM easting/northing in the final array dimension")
    points.setflags(write=False)
    inventory_and_geometry = tuple(reader.inventory_for(points) for reader in readers)
    inventories = tuple(item[0] for item in inventory_and_geometry)
    geometry = tuple(item[1:] for item in inventory_and_geometry)
    expected = tuple(m.bytes if r.fetch else 0 for r,m in zip(readers,inventories,strict=True))
    metadata = sum(r.network_bytes for r in readers)
    fits = metadata + sum(expected) <= total_cap and all(
        r.network_bytes+n <= min(per_asset_cap,r.max_network_bytes)
        for r,n in zip(readers,expected,strict=True)
    )
    return SamplingPlan(readers,points,inventories,geometry,total_cap,per_asset_cap,
                        metadata,sum(expected),fits)


def plan(assets, archive, zone, points, *, per_asset_cap=DEFAULT_PER_ASSET_CAP,
         total_cap=DEFAULT_TOTAL_CAP, network=True):
    assets = tuple(validate_asset(asset) for asset in assets)
    verify_single_overpass(assets)
    readers = open_assets(assets,archive,zone,per_asset_cap=per_asset_cap,
                          total_cap=total_cap,network=network)
    return plan_open(readers,points,per_asset_cap=per_asset_cap,total_cap=total_cap)


def measure(plan):
    """Read a complete budgeted plan and put the first finite slice at each point."""
    if not plan.fits or plan.used or any(r._used for r in plan.readers):
        raise RuntimeError("Measurements require an unused plan within its declared limits")
    plan.used = True
    pooled = np.full(plan.points.shape[:-1],np.nan,dtype=np.float32)
    receipts = []
    for reader, inventory, (eligible, incidence) in zip(plan.readers,plan.inventories,plan.geometry,strict=True):
        reader.inventory = inventory
        try:
            _, _, power = reader.sample(plan.points)
        finally:
            reader.inventory = None
        inherited = np.isfinite(pooled)
        actual = np.isfinite(power)
        pooled[~inherited] = power[~inherited]
        receipts.append(dict(**reader.asset, **reader.receipt,
                             geometric_points=len(eligible), incidence_angle_deg_q05_q50_q95=incidence,
                             added_finite_points=int((actual & ~inherited).sum()),
                             overlap_finite_points=int((actual & inherited).sum())))
    assert sum(a["network_bytes"] for a in receipts) <= plan.metadata_bytes + plan.expected_range_bytes
    assert int(np.isfinite(pooled).sum()) == sum(a["added_finite_points"] for a in receipts)
    return pooled, receipts


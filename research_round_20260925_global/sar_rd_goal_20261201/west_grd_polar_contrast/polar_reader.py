"""Separate public VV and VH asset validation with the existing halo sampling kernel."""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import LinearNDInterpolator
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "west_grd_tile_recovery"))
from halo import HaloGRD
from raster import ANNOTATION_LIMIT, HEADER_SIZE, PRODUCT_ID, RasterGeometry, public_asset

DEFAULT_NETWORK_BYTES = 112 << 20
MAX_NETWORK_BYTES = 256 << 20


def paired_assets(product, measurement, annotation, polarization):
    if polarization not in {"VH", "VV"}:
        raise ValueError("Use registered Sentinel-1 polarizations VH or VV")
    mode = polarization.lower()
    measurement = public_asset(measurement, product, f"measurement/iw-{mode}.tiff")
    annotation = public_asset(annotation, product, f"annotation/iw-{mode}.xml")
    if measurement.rsplit("/measurement/", 1)[0] != annotation.rsplit("/annotation/", 1)[0]:
        raise ValueError("Measurement and annotation belong to different public product paths")
    return measurement, annotation


class PolarGeometry(RasterGeometry):
    """Initialize exact original bilinear geometry from the requested polarization."""

    def __init__(self, xml, polarization):
        root = ET.fromstring(xml)
        if root.findtext(".//adsHeader/polarisation") != polarization:
            raise ValueError(f"Expected {polarization} annotation for the public measurement")
        self.shape = (int(root.findtext(".//numberOfLines")), int(root.findtext(".//numberOfSamples")))
        records = np.asarray(sorted(
            (int(p.findtext("line")), int(p.findtext("pixel")),
             float(p.findtext("latitude")), float(p.findtext("longitude")))
            for p in root.findall(".//geolocationGridPoint")
        ))
        if records.ndim != 2 or not np.isfinite(records).all():
            raise ValueError("Invalid GRD geolocation records")
        self.rows, self.cols = np.unique(records[:, 0]), np.unique(records[:, 1])
        rr, cc = np.meshgrid(self.rows, self.cols, indexing="ij")
        if (not np.array_equal(records[:, :2], np.column_stack((rr.ravel(), cc.ravel())))
                or (self.rows[0], self.cols[0]) != (0, 0)
                or (self.rows[-1], self.cols[-1]) != tuple(n - 1 for n in self.shape)):
            raise ValueError("Incomplete rectangular GRD geolocation grid")
        self.latlon = records[:, 2:].reshape(*rr.shape, 2)
        self.initial = LinearNDInterpolator(records[:, 2:], records[:, :2])


class PolarGRD(HaloGRD):
    """Validate separate public asset names by product and polarization.

    The VV archive namespace is always .../VV/<product>, with vv.xml and
    tiff_head.bin. It never consults the historical VH cache for a VV block.
    """

    def __init__(self, product, measurement_url, annotation_url, zone, local_root, *,
                 polarization, fetch=True, max_network_bytes=DEFAULT_NETWORK_BYTES):
        if PRODUCT_ID.fullmatch(product) is None or not 1 <= zone <= 60:
            raise ValueError("Expected a registered product identifier and a northern UTM zone")
        if not 0 <= max_network_bytes <= MAX_NETWORK_BYTES:
            raise ValueError("Ground-range acquisition uses at most 256 MiB per asset")
        measurement, annotation = paired_assets(product, measurement_url, annotation_url, polarization)
        self.polarization = polarization
        if polarization == "VH":
            super().__init__(product, measurement, annotation, zone, local_root, fetch=fetch,
                             max_network_bytes=max_network_bytes)
            return

        directory = Path(local_root).absolute()
        if directory.name.casefold() != "vv":
            directory = directory / "VV"
        self.folder = directory / product
        if "private" in (part.casefold() for part in self.folder.parts):
            raise ValueError("The VV cache must reside in an ordinary directory")
        self.measurement, self.annotation = measurement, annotation
        self.zone, self.fetch, self.max_network_bytes = zone, fetch, max_network_bytes
        self._packet, self._used = None, False
        self.network_bytes = self.local_tiles = self.network_tiles = self.network_failures = 0
        self._tiles, self._missing, self.receipt = OrderedDict(), set(), {}

        annotate = self._metadata("vv.xml", self.annotation, ANNOTATION_LIMIT)
        self.geometry = PolarGeometry(annotate, polarization)
        head = self._metadata("tiff_head.bin", self.measurement, HEADER_SIZE, start=0)
        self._tiff = tifffile.TiffFile(BytesIO(head))
        self.page = self._tiff.pages[0]
        if (not self.page.is_tiled or tuple(self.page.shape) != self.geometry.shape
                or self.page.dtype != np.dtype("uint16") or self.page.samplesperpixel != 1):
            raise ValueError("VV measurement disagrees with its COG or annotation layout")
        self.height, self.width = self.geometry.shape
        self.tile_height, self.tile_width = self.page.tilelength, self.page.tilewidth
        self.tile_cols = (self.width + self.tile_width - 1) // self.tile_width

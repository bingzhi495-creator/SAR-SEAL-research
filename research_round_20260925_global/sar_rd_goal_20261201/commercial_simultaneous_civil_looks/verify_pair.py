"""Verify separate public CPHD phase centers at a common epoch, with no SIGNAL reads."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import atan2, cos, degrees, radians, sin, sqrt
from pathlib import Path
import sys
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import numpy as np
import requests
import shapely
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase_history_rd"))
from sample import PublicFile, metadata, pvp_array


class AncillaryReader(PublicFile):
    """Retain same-object HTTP range checks and prevent accidental signal reads."""

    def __init__(self, url):
        super().__init__(url)
        self.signal_start = None
        self.verified_ranges = []

    def part(self, start, amount):
        if amount + self.total_read > 230_000 or (self.signal_start is not None and start + amount > self.signal_start):
            raise ValueError("Requested bytes exceed the CPHD ancillary-data scope")
        result = super().part(start, amount)
        self.verified_ranges.append([start, start+amount-1, sha256(result).hexdigest()])
        return result


def official_stac(url):
    address = urlsplit(url)
    if address.scheme != "https" or address.hostname != "umbra-open-data-catalog.s3.us-west-2.amazonaws.com":
        raise ValueError("Expected the official public Umbra endpoint")
    with requests.Session() as session:
        session.trust_env = False
        with session.get(url, timeout=(6, 12), stream=True, allow_redirects=False, auth=lambda req: req,
                         headers={"Accept-Encoding": "identity"}) as r:
            r.raise_for_status()
            raw = r.raw.read(22_001, decode_content=True)
    if len(raw) > 22000:
        raise ValueError("Unexpectedly large scene descriptor")
    return json.loads(raw), dict(url=url, bytes=len(raw), sha256=sha256(raw).hexdigest())


def official_cphd(public_stac):
    address = urlsplit(public_stac)
    prefix = address.path.lstrip("/").rsplit("/", 1)[0] + "/"
    base = f"{address.scheme}://{address.netloc}"
    with requests.Session() as session:
        session.trust_env = False
        with session.get(base + "/", params={"list-type": 2, "prefix": prefix, "max-keys": 12},
                         timeout=(6, 12), stream=True, allow_redirects=False, auth=lambda req: req) as response:
            response.raise_for_status()
            raw = response.raw.read(20001, decode_content=True)
    if len(raw) > 20000:
        raise ValueError("Unexpectedly large official scene listing")
    listing = ElementTree.fromstring(raw)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    if listing.findtext("s3:IsTruncated", namespaces=ns) != "false":
        raise ValueError("Truncated public scene listing")
    item, = (item for item in listing.findall("s3:Contents", ns)
             if item.findtext("s3:Key", namespaces=ns).endswith("_CPHD.cphd"))
    key = item.findtext("s3:Key", namespaces=ns)
    if not key.startswith(prefix):
        raise ValueError("Public CPHD key is outside the queried scene")
    return dict(url=base + "/" + quote(key), bytes=int(item.findtext("s3:Size", namespaces=ns)),
                etag=item.findtext("s3:ETag", namespaces=ns), listing_bytes=len(raw), listing_sha256=sha256(raw).hexdigest())


def epoch(clock):
    return datetime.fromisoformat(clock.replace("Z", "+00:00")).timestamp()


def time_of(pvp):
    return (pvp["RcvTime"] + pvp["TxTime"]) / 2.


class Aperture:
    def __init__(self, entry):
        self.stac, self.stac_receipt = official_stac(entry["public_stac"])
        self.properties = self.stac["properties"]
        if self.stac["id"] != entry["product_id"] or self.properties["platform"] != entry["platform"]:
            raise ValueError("Product or platform disagree with the discovery index")
        self.asset_listing = official_cphd(entry["public_stac"])
        self.source = AncillaryReader(self.asset_listing["url"])
        self.source.session.trust_env = False
        self.meta = metadata(self.source)
        if (self.source.size, self.source.etag) != (self.asset_listing["bytes"], self.asset_listing["etag"]):
            raise ValueError("CPHD object length / ETag disagree with the public listing")
        version, xml, blocks, sign, fmt = self.meta
        self.source.signal_start = blocks["SIGNAL"][0]
        if any(end >= self.source.signal_start for _, end, _ in self.source.verified_ranges):
            raise ValueError("CPHD metadata ranges intersect the signal block")
        channel, = xml.findall("Data/Channel")
        self.count = int(channel.findtext("NumVectors"))
        self.start_utc = epoch(xml.findtext("Global/Timeline/CollectionStart"))
        self.cp_hd_type = xml.findtext("CollectionID/CollectType")
        if self.cp_hd_type != "MONOSTATIC":
            raise ValueError("Expected two independent monostatic collections")
        self.apc = xml.find("ReferenceGeometry/Monostatic")
        self.first_pvp = pvp_array(self.source, self.meta, 0, 1)[1]
        self.last_pvp = pvp_array(self.source, self.meta, self.count-1, 1)[1]
        self.first = float(time_of(self.first_pvp)[0])
        self.last = float(time_of(self.last_pvp)[0])

    def phase_center(self, timestamp):
        relative = timestamp - self.start_utc
        index = round((relative-self.first)/(self.last-self.first) * (self.count-1))
        for _ in range(5):
            from_index = max(0,index-24)
            until = min(self.count,index+25)
            batch = pvp_array(self.source,self.meta,from_index,until-from_index)[1]
            actual = time_of(batch)
            if not np.all(np.diff(actual)>0):
                raise ValueError("Per-pulse reference epochs are not strictly monotone")
            if actual[0] <= relative <= actual[-1]:
                upper = min(len(actual)-1,int(np.searchsorted(actual,relative,side="right")))
                lower = max(0,upper-1)
                span = (actual[upper]-actual[lower])
                fraction = (relative-actual[lower])/span if span else 0.
                av = (batch["TxPos"] + batch["RcvPos"])/2
                return av[lower]+fraction*(av[upper]-av[lower]), float(span), from_index+lower
            spacing = float(np.median(np.diff(actual)))
            delta = (relative - actual[index-from_index])/spacing
            index = min(self.count-1,max(0,round(index+delta)))
        raise ValueError("Did not obtain a common-epoch PVP bracket under the metadata limit")

    def evidence(self):
        return dict(platform=self.properties["platform"], official_stac=self.stac_receipt, official_cphd=self.source.url,
                    official_listing=self.asset_listing, object_bytes=self.source.size, object_etag=self.source.etag, headers_and_pvp_bytes=self.source.total_read,
                    type=self.cp_hd_type, signal_start_byte=self.source.signal_start, stac_begin=self.properties["start_datetime"], stac_end=self.properties["end_datetime"],
                    first_mid_tx_receive_utc=emit(self.start_utc+self.first), last_mid_tx_receive_utc=emit(self.start_utc+self.last),
                    actual_first_tx_utc=emit(self.start_utc+float(self.first_pvp["TxTime"][0])),
                    actual_last_tx_utc=emit(self.start_utc+float(self.last_pvp["TxTime"][0])),
                    reference_azimuth_deg=float(self.apc.findtext("AzimuthAngle")),
                    reference_incidence_deg=float(self.apc.findtext("IncidenceAngle")),
                    validated_byte_ranges=self.source.verified_ranges)


def emit(unix):
    return datetime.fromtimestamp(unix, timezone.utc).isoformat()


def mapped_ocean(cache, area):
    coast, = json.loads((cache / "ocean.json").read_bytes())["features"]
    sea = shapely.make_valid(shape(coast["geometry"]))
    wet = area.intersection(sea)
    if wet.is_empty or not wet.area:
        raise ValueError("No mapped sea in the paired footprints")
    return sea.covers(area), wet


def angles(point, centers):
    lon, lat = map(radians,(point.x,point.y))
    f = .0066943799901413165
    rn = 6378137. / sqrt(1.-f*sin(lat)**2)
    surface = np.asarray([rn*cos(lat)*cos(lon), rn*cos(lat)*sin(lon), rn*(1.-f)*sin(lat)])
    east = np.asarray([-sin(lon),cos(lon),0.])
    north = np.asarray([-sin(lat)*cos(lon), -sin(lat)*sin(lon), cos(lat)])
    basis = np.stack([east,north],axis=1)
    v = np.asarray(centers)-surface
    u = v/np.linalg.norm(v,axis=1,keepdims=True)
    h = u@basis
    s = np.linalg.svd(h,compute_uv=False)
    return dict(horizontal_los_angle_deg=degrees(atan2(abs(np.linalg.det(h)),h[0]@h[1])),
                same_utc_los_3d_angle_deg=degrees(atan2(np.linalg.norm(np.cross(*u)),u[0]@u[1])),
                condition_number=float(s[0]/s[1]), weak_direction_noise_factor=float(1./s[1]),
                public_phase_center_baseline_km=float(np.linalg.norm(centers[0]-centers[1])/1e3))


def check(cache):
    selected = json.loads((HERE/"candidates.json").read_text(encoding="utf-8"))["port_candidates"][0]
    if (selected["commercial_port_context"] != "Busan" or selected["gap_seconds_signed"] >= 0
            or any(scene["provider"] != "umbra" or not scene["start"].startswith("2023-06-20") for scene in selected["official_sources"])):
        raise ValueError("Unexpected candidate changed the fixed field check")
    with ThreadPoolExecutor(3) as pool:
        sensors = list(pool.map(Aperture,selected["official_sources"]))
        try:
            first = max(sensor.start_utc+sensor.first for sensor in sensors)
            last = min(sensor.start_utc+sensor.last for sensor in sensors)
            if not first < last:
                raise ValueError("The real platform observations do not overlap")
            common = shapely.force_2d(shape(sensors[0].stac["geometry"])).intersection(shapely.force_2d(shape(sensors[1].stac["geometry"])))
            clock = (first+last)/2
            cov = pool.submit(mapped_ocean,cache,common)
            sample = list(pool.map(lambda sensor:sensor.phase_center(clock),sensors))
            centers = [t[0] for t in sample]
            ocean_only, wet = cov.result()
            footprint = common.centroid
            sea_point = wet.representative_point()
            scale = 12364. * cos(radians(footprint.y))
            area = common.area * scale
            return dict(common_effective_mid_tx_receive_overlap_s=last-first, common_comparison_utc=emit(clock),
                        common_metadata_footprint_area_approx_km2=area, natural_earth_water_fraction=wet.area/common.area,
                        common_mapped_water_area_approx_km2=wet.area*scale,
                        geometry_at_representative_mapped_water_point=angles(sea_point,centers),
                        water_only_per_natural_earth=ocean_only, pvp_bracket_spans_s=[t[1] for t in sample],
                        pvp_bracket_indices=[t[2] for t in sample], geometry=angles(footprint,centers),
                        satellites=[sensor.evidence() for sensor in sensors],
                        has_synchronized_signal_validation=False, vessel_refs_read=False, signal_bytes_read=0)
        finally:
            for sensor in sensors:
                sensor.source.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("catalog_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.catalog_cache)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "satellites"}), flush=True)

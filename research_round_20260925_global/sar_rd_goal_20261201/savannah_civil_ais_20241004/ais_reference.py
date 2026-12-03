"""Return bounded same-scene Savannah vessel references without saving any AIS points."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pyarrow.parquet as pq
from pyproj import Geod
import requests
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "charleston_civil_ais_reference"))
from ais_reference import ARM_NAMES, ARCHIVE, ARCHIVE_SIZE, RangedZip, extract_reference

CLOCK = PUBLIC / "capella_civil_ais_intake" / "native_clock.json"
PRODUCT = "CAPELLA_C09_SS_CPHD_HH_20241004005327_20241004005341"
MEMBER = "year=2024/month=10/pings_2024-10-04.parquet"
EXPECTED_ROWS = 112_843
EXPECTED_SIZE = 1_214_106
CRC32 = 0x00B90D38
SOURCE_DAY = "ais-2024-10-04.csv.zst"
MAX_ARCHIVE_BYTES = 2 << 20


class ReadBudgetZip(RangedZip):
    def read(self, length=-1):
        remaining = self.size - self.position
        requested = remaining if length < 0 else min(length, remaining)
        if self.body_bytes + requested > MAX_ARCHIVE_BYTES:
            raise ValueError("Savannah AIS transfer would exceed two MiB")
        return super().read(length)


def read_stac(session, url):
    with session.get(url, stream=True, timeout=(8, 15),
                     headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(28001)
    if len(data) > 28000:
        raise ValueError("Public radar metadata exceeds the read cap")
    return json.loads(data),len(data)


def scene(session):
    receipt, = [x for x in json.loads(CLOCK.read_bytes()) if x["product_id"] == PRODUCT]
    phase, phase_size = read_stac(session,receipt["cphd_stac"])
    focus, focus_size = read_stac(session,receipt["gec_stac"])
    p_id,f_id=(j["properties"]["capella:collect_id"] for j in (phase,focus))
    if p_id!=f_id or phase["id"]!=PRODUCT:
        raise ValueError("Mismatched public radar collection")
    footprint=shape(phase["geometry"]).intersection(shape(focus["geometry"]))
    area=abs(Geod(ellps="WGS84").geometry_area_perimeter(footprint)[0])/1e6
    if not footprint.is_valid or abs(area-receipt["common_area_km2"])>1e-5:
        raise ValueError("Verified common-footprint boundary changed")
    return receipt,footprint,area,phase_size+focus_size


def read_day(session):
    stream=ReadBudgetZip(session,ARCHIVE,ARCHIVE_SIZE)
    with ZipFile(stream) as identity_archive:
        member=identity_archive.getinfo(MEMBER)
        if member.CRC!=CRC32 or member.compress_size!=EXPECTED_SIZE:
            raise ValueError("The verified official-source day member changed")
        p=pq.ParquetFile(BytesIO(identity_archive.read(member)))
        names=set(p.schema_arrow.names)
        speed=next((k for k in ("sog","SOG","sog_knots","speed_kn","speed_over_ground") if k in names), None)
        required=["mmsi","timestamp","lon","lat","vessel_type","source_file"]
        frame=p.read(columns=required+([speed] if speed else [])).to_pandas()
    if len(frame)!=EXPECTED_ROWS or set(frame.source_file)!={SOURCE_DAY}:
        raise ValueError("AIS source provenance changed")
    return frame,speed,dict(archive=ARCHIVE,member=MEMBER,compressed_member_bytes=member.compress_size,
                            verified_member_crc32=f"{CRC32:08x}",complete_day_rows=len(frame),
                            original_noaa_day_member=SOURCE_DAY,reported_speed_column=speed,
                            transfer_bytes=stream.body_bytes,range_requests=stream.requests)


def load_reference():
    """Return in-memory groups of ephemeral positions, followed by an anonymous receipt."""
    with requests.Session() as session:
        session.trust_env=False
        session.auth=lambda request:request
        clock,footprint,area,radar_metadata_bytes=scene(session)
        frame,speed,source=read_day(session)
    times=tuple(clock["tx"]["orbit_aligned_first_middle_last_utc"])
    arms,summary=extract_reference(frame,speed,footprint,clock=times)
    ordinal={name:{row.reference_index for row in points} for name,points in arms.items()}
    range_by_arm={}
    for name,points in arms.items():
        speeds=[point.speed_kn for point in points if point.speed_kn is not None]
        range_by_arm[name]=dict(speed_semantics="endpoint_chord" if name.startswith("bracket_") else "AIS_reported",
                                speed_available=len(speeds),speed_range_kn=[min(speeds),max(speeds)] if speeds else None,
                                at_least_1_kn=sum(s>=1 for s in speeds))
    summary.update(product=PRODUCT,tx_utc=times,
                   tx_orbit_holdout_max_residual_m=clock["tx"]["four_held_out_position_residual_max_m"],
                   common_nominal_footprint_km2=area,clock_receipt_sha256=sha256(CLOCK.read_bytes()).hexdigest(),
                   observations_overlap={f"{a}__{b}":len(ordinal[a]&ordinal[b])
                                         for i,a in enumerate(ARM_NAMES) for b in ARM_NAMES[i+1:]},
                   per_arm_speed=range_by_arm,source=source,radar_catalogue_bytes=radar_metadata_bytes,
                   candidate_or_waveform_data_read=False,ais_rows_or_positions_saved=False)
    return arms,summary


if __name__=="__main__":
    _, receipt=load_reference()
    print(json.dumps(receipt,indent=2,allow_nan=False))


"""Read the Figshare AIS projection for the existing October Sentinel-1 IW sea survey."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
from struct import unpack
import sys
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq
import requests
from pyproj import Transformer
from scipy import ndimage
import shapely
from shapely.geometry import Point
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "charleston_all_ais_projected_read"))
from projected_read import SparseFile

URL = "https://api.figshare.com/v2/file/download/54720737"
SIZE = 1_084_806_012
TAIL = 65_536
MAX_BYTES = 30_000_000
PART_LIMIT = 1_048_576
COLUMNS = ("lat", "lon", "timestamp", "mmsi", "sog", "type")
DATE = "2024-10-26"


def get_exact(first, last, etag=None):
    for _ in range(3):
        try:
            with requests.Session() as s:
                s.auth = lambda q: q
                with s.get(URL, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
                           stream=True, timeout=(7,14)) as r:
                    stable = r.headers.get("ETag")
                    host = urlparse(r.url).hostname or ""
                    if (r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {first}-{last}/{SIZE}"
                            or not host.endswith(".r2.cloudflarestorage.com")
                            or not stable or (etag is not None and stable != etag)):
                        continue
                    body = r.raw.read(last-first+1)
                    if len(body) == last-first+1:
                        return body, stable
        except (requests.RequestException, OSError):
            continue
    raise OSError(f"No verified Figshare partial body for {first}-{last}")


def metadata():
    tail, etag = get_exact(SIZE-TAIL, SIZE-1)
    length, = unpack("<I", tail[-8:-4])
    if tail[-4:] != b"PAR1" or not 0 < length <= TAIL-8:
        raise ValueError("Unexpected Parquet trailer")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-length-8:]))
    assert meta.num_rows == 91_111_731 and meta.num_row_groups == 87
    return tail, etag, meta, length


def select(meta, low, high):
    projected, groups = [], []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        stats = group.column(meta.schema.names.index("timestamp")).statistics
        if stats is None or not stats.has_min_max:
            raise ValueError("Unverified temporal extent")
        if high < stats.min or low > stats.max:
            continue
        groups.append(dict(index=i, n=group.num_rows, first=stats.min, last=stats.max))
        for name in COLUMNS:
            col = group.column(meta.schema.names.index(name))
            offset = min(col.data_page_offset, col.dictionary_page_offset or col.data_page_offset)
            projected.append((offset, offset+col.total_compressed_size-1))
    ordered = sorted(projected)
    if not groups or not all(a[1] < b[0] for a,b in zip(ordered,ordered[1:])):
        raise ValueError("Invalid sparse projection")
    if TAIL + sum(b-a+1 for a,b in ordered) > MAX_BYTES:
        raise ValueError("Projection exceeds application-byte budget")
    return groups, ordered


def times_and_domains(project, data):
    sys.path.insert(0, str(project / "denmark_rd_blind_search"))
    from search import ring_sum, domain_geometry
    sys.path.insert(0, str(project / "october_reference_scoring"))
    from score import read_instrument, position

    summary = json.loads((project / "october_independent_pass" / "domain.json").read_bytes())
    inst = read_instrument(data/"october_focus_reference/private/matched_bursts.geojson", summary["groups"])
    domains = {}
    for descriptor in summary["parts"]:
        group = descriptor["group"]
        pieces = []
        for part in descriptor["parts"]:
            path = data / "october_independent_pass/private" / str(group) / ("sea_"+part["suffix"]+".npz")
            with np.load(path, allow_pickle=False) as z:
                mask = z["mask"]
                valid = mask & np.isfinite(z["power"]) & (z["power"]>0) & np.isfinite(z["reference"]) & (z["reference"]>0)
                core = ndimage.binary_erosion(valid,structure=np.ones((3,3))) & (ring_sum(valid.astype("i4"))>=100)
                xy = np.full(mask.shape+(2,), np.nan)
                xy[mask] = z["xy"]
            assert int(core.sum()) == part["searched_cells"]
            pieces.append(domain_geometry(xy,core)[0])
        poly = unary_union(pieces)
        assert abs(poly.area/1e6 - descriptor["group_union_km2"]) < 1.e-6
        domains[group] = poly
    area = unary_union(list(domains.values())).area / 1.e6
    assert abs(area-summary["combined_exposure_km2"]) < 1.e-6
    return inst, position, domains, area


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--compare-dma", action="store_true")
    args = parser.parse_args()
    output = HERE / "receipt.json"
    if output.exists() and not args.verify:
        raise FileExistsError("Preserve the existing projected read receipt")
    inst, position, physical_domains, area = times_and_domains(args.project,args.data)
    interval = [datetime.fromisoformat(f"{DATE}T05:{s}+00:00").timestamp() for s in ("08:08","09:40")]
    times = [t for _,t in inst.values()]
    assert interval[0] <= min(times)-30 and max(times)+30 <= interval[1]
    tail, etag, meta, meta_length = metadata()
    groups, ordered = select(meta,*interval)
    print(f"Projected {len(groups)} row groups and {TAIL+sum(b-a+1 for a,b in ordered)} bytes",flush=True)
    def part(span):
        first,last = span
        data,_ = get_exact(first,last,etag)
        return first,data
    ranges = [(start, min(stop, start+PART_LIMIT-1))
              for first,stop in ordered for start in range(first,stop+1,PART_LIMIT)]
    with ThreadPoolExecutor(6) as workers:
        spans = list(workers.map(part, ranges))
    spans += [(SIZE-TAIL, tail)]
    with pq.ParquetFile(SparseFile(spans,SIZE)) as pf:
        table = pf.read_row_groups([g["index"] for g in groups], list(COLUMNS), use_threads=False)
    assert len(table) == sum(g["n"] for g in groups)
    columns = {key:table[key].to_numpy() for key in COLUMNS}
    t = columns["timestamp"]
    temporal = (t>=interval[0]) & (t<=interval[1]) & np.isfinite(columns["lat"]) & np.isfinite(columns["lon"])
    projector = Transformer.from_crs(4326,3035,always_xy=True).transform
    real = {g:set() for g in inst}
    hits = {g:set() for g in inst}
    measured_positions = defaultdict(dict)
    track = defaultdict(lambda:defaultdict(set))
    types, moving = defaultdict(set), set()
    for j in np.flatnonzero(temporal):
        key = int(columns["mmsi"][j])
        if key <= 0 or not (-90 <= columns["lat"][j] <= 90 and -180 <= columns["lon"][j] <= 180):
            continue
        pt = (float(columns["lon"][j]),float(columns["lat"][j]))
        track[key][int(t[j])].add(pt)
        if np.isfinite(columns["type"][j]):
            types[key].add(int(columns["type"][j]))
        if np.isfinite(columns["sog"][j]) and .5 <= columns["sog"][j] <= 50:
            moving.add(key)
    nominal, physical, varying, blocked = set(), set(), set(), 0
    for key, timeline in track.items():
        series = sorted(timeline), timeline
        for g,(geom,mid) in inst.items():
            xy, conflict = position(series,mid)
            blocked += int(conflict)
            if xy is None:
                continue
            p = Point(*xy)
            if geom.covers(p):
                nominal.add(key)
                real[g].add(key)
            projected = np.asarray(projector(*xy))
            if physical_domains[g].covers(Point(*projected)):
                physical.add(key)
                hits[g].add(key)
                measured_positions[str(key)][g] = projected
                if len(set().union(*timeline.values()))>1 and key in moving:
                    varying.add(key)
    report = dict(date=DATE, source_id=54720737, object_bytes=SIZE, archive_rows=meta.num_rows,
                  row_groups_total=meta.num_row_groups, verified_etag=etag, footer_bytes=meta_length,
                  transport_bytes=sum(len(b) for _,b in spans), source_groups=groups,
                  columns=list(COLUMNS), exact_time_window_utc=[datetime.fromtimestamp(t,timezone.utc).isoformat() for t in interval],
                  decoded_projected_rows=len(table), roi_mixed_messages_in_time_window=int(temporal.sum()),
                  record_conflict_contacts=blocked, actual_measured_search_area_km2=area,
                  keys_interpolated_in_nominal_group_footprints=len(nominal),
                  keys_interpolated_in_measured_search_mask=len(physical),
                  measured_keys_reporting_motion_with_position_changes=len(varying),
                  group_unique_references_in_measured={g:len(k) for g,k in hits.items()},
                  group_unique_references_in_nominal={g:len(k) for g,k in real.items()},
                  measured_keys_with_one_stable_self_reported_type=sum(len(types[k])==1 for k in physical),
                  formal_confirmation_scored=False, independently_reported_broadcasts_not_deduplicated_against_dma=True,
                  source_messages_lack_dynamic_static_indicator=True)
    payload=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf8")
    if args.verify:
        if output.read_bytes()!=payload:
            raise ValueError("Independent rescan result differs")
        (HERE/"verification.json").write_text(json.dumps(dict(receipt_sha256=sha256(payload).hexdigest(),
            formal_confirmation_scored=False),sort_keys=True,indent=2)+"\n",encoding="utf8",newline="\n")
    else:
        output.write_bytes(payload)
    print(payload.decode("utf8"),flush=True)
    if args.compare_dma:
        from score import collect, references

        archive = args.data / "independent_pass_inventory/catalog_cache/aisdk-2024-10-26.zip"
        previous = json.loads((args.project / "october_reference_scoring/results.json").read_bytes())
        tracks, crc, scanned = collect(archive, times)
        official, cohort = references(tracks, inst, physical_domains, projector)
        assert crc == previous["day_archive_crc32"] and scanned == previous["rows_streamed"]
        assert cohort == previous["cohort"]
        shared = measured_positions.keys() & official.keys()
        gaps = [float(np.linalg.norm(measured_positions[key][g] - official[key][g]))
                for key in shared for g in measured_positions[key].keys() & official[key].keys()]
        comparison = dict(reviewed_official_keys=len(official), alternate_measured_keys=len(physical),
                          shared_same_broadcast_keys=len(shared), shared_same_group_contacts=len(gaps),
                          largest_shared_location_gap_m=max(gaps,default=None),
                          alternate_measured_keys_outside_official_cohort=len(physical)-len(shared),
                          prior_official_aggregation_reproduced=True, official_day_rows=scanned,
                          formal_confirmation_scored=False)
        dest = HERE/"dma_comparison.json"
        result = json.dumps(comparison,sort_keys=True,indent=2,allow_nan=False)+"\n"
        if dest.exists() and dest.read_text(encoding="utf8")!=result:
            raise ValueError("Independently rescanned DMA comparison differs")
        dest.write_text(result,encoding="utf8",newline="\n")
        print(result,flush=True)


if __name__ == "__main__":
    main()

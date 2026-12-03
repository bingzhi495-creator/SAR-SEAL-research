"""One streaming NOAA day for Long Beach; compare only anonymous aggregate geometry coverage."""
import io
import json
from pathlib import Path
import time

import pandas as pd
import requests
import shapely
from urllib3.exceptions import HTTPError as TransportError
import zstandard

from admit import PUBLIC, official_support, extract_reference

HERE = Path(__file__).resolve().parent
DATE = "2025-02-02"
ARCHIVE = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-02-02.csv.zst"
TOTAL_BYTES = 208756063
ETAG = "0x8DE89A8F239DAB3"
COLUMNS = {"mmsi":"mmsi", "basedatetime":"timestamp", "lat":"lat", "lon":"lon",
           "sog":"sog", "vesseltype":"vessel_type"}


def key(field):
    return ''.join(c.lower() for c in field if c.isalnum())


class CountingBody:
    def __init__(self, raw, limit_time):
        self.raw = raw
        self.deadline = limit_time
        self.count = 0

    def read(self, n):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Official daily stream exceeded the wall time cap")
        n = min(n, TOTAL_BYTES - self.count)
        if n == 0:
            return b""
        block = self.raw.read(n)
        self.count += len(block)
        return block


def screen(rows, stac, support, wgs, short_clock, nominal_clock):
    groups, meta = extract_reference(rows, "sog", stac, clock=short_clock)
    nominal, _ = extract_reference(rows, "sog", stac,
        clock=[nominal_clock[0], short_clock[1], nominal_clock[-1]])
    groups["nominal_aperture_direct"] = nominal["direct_interval"]
    keep_role, output = {}, {}
    for role, points in groups.items():
        x, y = wgs.transform([p.lon for p in points], [p.lat for p in points])
        keep = shapely.covers(support, shapely.points(x, y))
        points_in = [p for p, ok in zip(points, keep, strict=True) if ok]
        speeds = [p.speed_kn for p in points_in if p.speed_kn is not None]
        output[role] = dict(in_official_footprint=len(points), on_common_modeled_water=len(points_in),
            speed_available=len(speeds), speed_ge1=sum(sp >= 1 for sp in speeds))
        keep_role[role] = {p.reference_index for p in points_in}
    return dict(reference_roles=output, supported_unique=len(set().union(*keep_role.values())),
                supported_direct_or_near30_or_bracket60=len(keep_role["direct_interval"] |
                keep_role["nearest_30s"] | keep_role["bracket_60s"]),
                padded_filtered_rows=meta["expanded_scope_rows"],
                conflict_count=meta["class_or_duplicate_position_conflicts"])


def main():
    out = HERE / "noaa_feb02_aggregate.json"
    prior = json.loads(out.read_bytes()) if out.exists() else None
    if prior and (prior.get("compressed_bytes_streamed") != 0 or prior.get("requested_day_fully_streamed")):
        raise FileExistsError("Refusing another day stream after a prior transfer")
    target = next(q for q in json.loads((PUBLIC/"newark_march19_bounded_rd/intake.json").read_bytes())["items"]
                  if q["date"] == DATE)
    sources = json.loads((PUBLIC/"us_port_cphd_reference_screen/intake.json").read_bytes())["cases_2025"]
    nominal = next(q["utc_start_center_stop"] for q in sources if q["utc_start_center_stop"][0].startswith(DATE))
    radar, stac, common, wgs = official_support(target)
    origin = pd.Timestamp(radar["pvp_clock"][1]).tz_localize(None)
    start = (origin - pd.Timedelta(seconds=180)).strftime("%Y-%m-%dT%H:%M:%S")
    end = (origin + pd.Timedelta(seconds=180)).ceil("s").strftime("%Y-%m-%dT%H:%M:%S")
    west, south, east, north = stac.bounds
    fields = list(COLUMNS.values())
    t0 = time.monotonic()
    selected = []
    full_rows = 0
    count = None
    receipt = dict(source=ARCHIVE, official_noaa_source="https://www.fisheries.noaa.gov/inport/item/77594",
                   content_length=TOTAL_BYTES, source_etag=ETAG, date=DATE,
                   pvp_clock=radar["pvp_clock"], radar_source_etag=radar["etag"],
                   common_water_cells=radar["count_common_modeled_core"],
                   common_water_km2=radar["area_common_modeled_core_km2"], signal_bytes_read=0,
                   image_pixel_bytes_read=0, ais_raw_saved=False, release_roles="cargo and tanker types 70–89",
                   requested_day_fully_streamed=False)
    try:
        with requests.Session() as s:
            s.trust_env = False
            h = {"Accept-Encoding":"identity"}
            with s.get(ARCHIVE, headers=h, stream=True, allow_redirects=False, timeout=(5,9)) as response:
                if (response.status_code != 200 or response.headers.get("ETag", "").strip('"') != ETAG or
                    int(response.headers.get("Content-Length", 0)) != TOTAL_BYTES):
                    raise ValueError("Official daily object version or size changed")
                count = CountingBody(response.raw, t0 + 150)
                with zstandard.ZstdDecompressor().stream_reader(count, read_across_frames=True) as z:
                    with pd.read_csv(io.BufferedReader(z), usecols=lambda name:key(name) in COLUMNS,
                                     chunksize=180000, low_memory=False) as reader:
                        for frame in reader:
                            full_rows += len(frame)
                            frame = frame.rename(columns={c:COLUMNS[key(c)] for c in frame.columns})
                            filtered = frame.loc[frame.lon.between(west-.018, east+.018) &
                                frame.lat.between(south-.018, north+.018) & frame.vessel_type.between(70,89), fields].copy()
                            normalized = filtered.timestamp.astype(str).str[:19].str.replace(" ","T",regex=False)
                            small = filtered.loc[normalized.between(start,end), fields]
                            if not small.empty:
                                selected.append(small)
        if count.count != TOTAL_BYTES:
            raise ValueError("Official day stream incomplete")
        rows = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=fields)
        receipt.update(screen(rows, stac, common, wgs, radar["pvp_clock"], nominal))
        receipt.update(requested_day_fully_streamed=True, official_rows_scanned=full_rows)
    except (requests.RequestException, TransportError, TimeoutError, OSError, ValueError, zstandard.ZstdError) as exc:
        receipt["terminal"] = type(exc).__name__
    receipt.update(compressed_bytes_streamed=count.count if count is not None else 0,
                   elapsed_seconds=round(time.monotonic()-t0,2))
    if prior:
        receipt["prior_header_only_terminal"] = prior.get("terminal")
    with out.open("w", encoding="utf-8") as f:
        json.dump(receipt,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps(receipt,indent=2),flush=True)


if __name__ == "__main__":
    main()

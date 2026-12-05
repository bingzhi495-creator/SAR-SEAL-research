"""Join the released Ai2 Sentinel-1 annotation inventory to the public RFInject catalogue."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import requests


REVISION = "60b003d059937a9fcddbf6e1c9b64c00c33c0279"
URL = f"https://raw.githubusercontent.com/allenai/vessel-detection-sentinels/{REVISION}/data/metadata.sqlite3"
BYTES = 18_935_808
DB_SHA = "d3a8bbd6c6685a6f8bb685f122b37fda613649d6da4c450e3240cace353ca2ac"
TOLERANCE = timedelta(seconds=70)
PATTERN = re.compile(r"(?i)(s1[a-d])-iw-raw-s-[a-z]+-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([\da-f]{6})\.zarr")


def utc(value, simplified=False):
    if simplified:
        return datetime.strptime(value.upper(), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        return stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def public_sources(inventory):
    data = inventory.read_bytes()
    rows = list(csv.DictReader(data.decode("utf-8").splitlines()))
    sources = []
    for row in rows:
        name = row["official_echo_collection"]
        match = PATTERN.fullmatch(name)
        if match is None:
            raise ValueError("Unexpected public RFInject product name")
        mission, first, last, orbit, datatake = match.groups()
        sources.append((name, mission.upper(), utc(first, True), utc(last, True), orbit, datatake.upper()))
    if len(sources) != 145 or len({row[0] for row in sources}) != 145:
        raise ValueError("Expected the previously verified 145-item public inventory")
    return sources, sha256(data).hexdigest()


def download_metadata(path):
    digest = sha256()
    total = 0
    with requests.Session() as session:
        session.auth = lambda req: req
        with session.get(URL, timeout=(10, 35), stream=True) as response:
            response.raise_for_status()
            with path.open("wb") as sink:
                for chunk in response.iter_content(64 * 1024):
                    total += len(chunk)
                    if total > BYTES:
                        raise ValueError("Public annotation database exceeded release size")
                    sink.write(chunk)
                    digest.update(chunk)
    if total != BYTES or digest.hexdigest() != DB_SHA:
        raise ValueError("Changed source bytes")


def inspect(db, sources):
    if db.execute("pragma quick_check").fetchone() != ("ok",):
        raise ValueError("Annotation database integrity check failed")
    q = ("from windows w join images i on i.id=w.image_id "
         "join datasets d on w.dataset_id=d.id join collections c on d.collection_id=c.id "
         "where c.name='sentinel1' and d.name='vessels' and d.task='point'")
    rows = db.execute("select distinct i.id,i.uuid,i.name,i.time " + q + " order by i.id").fetchall()
    if not rows:
        raise ValueError("Missing Sentinel-1 vessel-detection windows")
    counts = db.execute("select w.split,count(*),count(distinct i.id) " + q + " group by w.split").fetchall()
    total_windows, = db.execute("select count(*) " + q).fetchone()
    total_points, = db.execute("select count(*) from labels where window_id in (select w.id " + q + ")").fetchone()
    exact_points, = db.execute("select count(*) from (select distinct w.image_id,l.column,l.row "
                               "from labels l join windows w on w.id=l.window_id "
                               "where w.id in (select w.id " + q + "))").fetchone()
    if sum(row[1] for row in counts) != total_windows:
        raise ValueError("Split accounting does not cover all discovery windows")
    dates, examined, potential = set(), 0, []
    min_gap = None
    date_min, date_max = None, None
    for _, uuid, name, stamp in rows:
        clock = utc(stamp)
        date_min = min(date_min or clock, clock)
        date_max = max(date_max or clock, clock)
        for product, mission, start, end, orbit, datatake in sources:
            if clock.date() == start.date():
                dates.add(clock.date())
                examined += 1
                gap = max(start - clock, clock - end, timedelta())
                min_gap = min(min_gap, gap) if min_gap is not None else gap
            if start - TOLERANCE <= clock <= end + TOLERANCE:
                official_name = name if re.match("(?i)^S1[A-D]_IW_", name or "") else None
                identity = bool(official_name and official_name.upper().startswith(mission + "_IW_")
                                and f"_{orbit}_{datatake}_" in official_name.upper())
                potential.append(dict(raw_product=product, image_uuid=uuid, published_product_name=official_name,
                                      image_utc=clock.isoformat(), delta_from_raw_start_s=(clock-start).total_seconds(),
                                      mission_orbit_datatake_match=identity))
    return dict(sentinel1_detection_images=len(rows), sentinel1_detection_windows=total_windows,
                sentinel1_point_rows=total_points, sentinel1_distinct_image_pixel_points=exact_points,
                first_image_utc=date_min.isoformat(), last_image_utc=date_max.isoformat(),
                same_utc_date_count=len(dates), same_utc_date_pairs=examined, time_admitted_pairs=potential,
                nearest_same_date_clock_gap_s=None if min_gap is None else min_gap.total_seconds(),
                split_window_and_scene_counts={name:[windows, scenes] for name, windows, scenes in counts})


def run(inventory, output):
    sources, signature = public_sources(inventory)
    with TemporaryDirectory(dir=output.parent, prefix="source_") as cache:
        path = Path(cache) / "source.sqlite3"
        download_metadata(path)
        db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            audit = inspect(db, sources)
        finally:
            db.close()
    audit.update(source_url=URL, database_sha256=DB_SHA, database_bytes=BYTES,
                 rf_inject_inventory_sha256=signature, rf_inject_products=len(sources),
                 tolerance_seconds=TOLERANCE.total_seconds(), coordinates_persisted=False,
                 formal_engineering_scored=False)
    output.write_text(json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.inventory, args.output)

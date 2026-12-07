"""Bounded Warnemünde 97AF camera replay; no Sentinel measurement requests."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import runpy

from PIL import ExifTags, Image, ImageDraw
import requests
from urllib3.exceptions import HTTPError


HERE = Path(__file__).resolve().parent
VIDEO = runpy.run_path(str(HERE.parent / "warnemunde_dual_shore_camera_native" / "probe.py"))
PORT = VIDEO["CAMERA"]
LOCAL = ZoneInfo("Europe/Berlin")
CAMERA = VIDEO["CAMERAS"]
NORTH = "17966284375555791"
SOUTH = "17966284425395461"


def media_read(url, limit, offset):
    for direct in (False, True, False, True):
        try:
            return VIDEO["read"](url, limit, offset=offset, direct=direct)
        except (requests.RequestException, HTTPError, ValueError):
            continue
    raise RuntimeError(f"Unable to read exact public camera range of {limit} bytes at {offset}")


def sample_plan(video, plans, count, stride):
    VIDEO["decode_frames"].__globals__["read_media"] = media_read
    for attempt in range(3):
        try:
            media = VIDEO["media_url"](video)
            break
        except (requests.RequestException, HTTPError, ValueError):
            if attempt == 2:
                raise RuntimeError("Public camera archive did not return a media lookup") from None
    head, metadata = media_read(media, VIDEO["INDEX_CAP"], 0)
    index = VIDEO["movie_index"](head)
    starts = sorted({(min(index["sync"], key=lambda k: abs(k - p)) if count == 1 else p) for p in plans})
    if any(p not in index["sync"] for p in starts):
        raise ValueError("Group must start at an actual decoder anchor")
    with ThreadPoolExecutor(max_workers=3) as pool:
        decoded = list(pool.map(lambda i: VIDEO["decode_frames"](media, index, i, count, stride), starts))
    return [picture for block, _ in decoded for picture in block], {
        "video_id": video, "metadata": metadata, "samples": [row for _, row in decoded],
        "full_frame_count": sum(len(block) for block, _ in decoded),
    }


def live_clock(camera):
    """Independent server header and the image bytes drawn from that same response."""
    url = PORT + CAMERA[camera] + "/image"
    for direct in (False, True, False):
        try:
            with requests.Session() as session:
                session.trust_env = not direct
                session.auth = lambda req: req
                with session.get(url, timeout=(6, 13), stream=True) as response:
                    response.raise_for_status()
                    headers = response.headers.copy()
                    raw = response.raw.read(500_001, decode_content=True)
            if not 0 < len(raw) <= 500_000:
                raise ValueError("Live camera image exceeds bounded read")
            with Image.open(BytesIO(raw)) as source:
                source.load()
                image = source.copy()
                exif = image.getexif()
            now = datetime.now(timezone.utc)
            last = parsedate_to_datetime(headers["Last-Modified"])
            info = {"camera": camera, "url": url, "public_header_last_modified": last.isoformat(),
                    "headers_date": headers.get("Date"), "retrieval_utc": now.isoformat(),
                    "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
                    "server_header_in_berlin": last.astimezone(LOCAL).isoformat(),
                    "exif_temporal_fields": {ExifTags.TAGS[k]: str(exif[k]) for k in (306,36867,36881)
                                             if k in exif}}
            return image, info
        except (requests.RequestException, HTTPError, OSError, ValueError):
            continue
    raise RuntimeError(f"No successful camera response for {camera}")


def contact(frames, labels, path):
    tiles = 6
    sheet = Image.new("RGB", (tiles * 300, ((len(frames) + tiles - 1) // tiles) * 252))
    draw = ImageDraw.Draw(sheet)
    for j, (image, label) in enumerate(zip(frames, labels, strict=True)):
        x, y = j % tiles * 300, j // tiles * 252
        clock = image.crop((0, image.height - 30, min(299, image.width), image.height))
        image.thumbnail((299, 211))
        sheet.paste(image, (x, y))
        sheet.paste(clock, (x, y + 210))
        draw.text((x + 6, y + 239), str(label), fill="yellow")
    sheet.save(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("search", "bracket", "clock"), required=True)
    parser.add_argument("--anchor", type=int, nargs="+")
    parser.add_argument("--count", type=int, default=33)
    parser.add_argument("--video", default=NORTH, help="Identifier supplied by the public archive")
    parser.add_argument("--contact", type=Path)
    args = parser.parse_args()
    if args.mode == "clock":
        with ThreadPoolExecutor(max_workers=2) as pool:
            pairs = list(pool.map(live_clock, CAMERA))
        frames = [img for img, _ in pairs]
        readout = {"camera_responses": [row for _, row in pairs]}
        labels = [row["camera"] for _, row in pairs]
    else:
        starts = args.anchor or [3040, 3300, 3480, 3605, 3850, 4050]
        count = 1 if args.mode == "search" else args.count
        stride = 1 if count == 1 else 3
        frames, readout = sample_plan(args.video, starts, count, stride)
        labels = [row["sample_index_zero_based"] + shift for row in readout["samples"]
                  for shift in range(0, row["decode_count"], row["view_stride"])]
    if args.contact is not None:
        contact(frames, labels, args.contact)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(readout, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

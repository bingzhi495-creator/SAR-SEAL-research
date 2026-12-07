"""Read exact public harbor camera video frames around known IW RAW acquisitions."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import unpack_from
from urllib.parse import urljoin, urlsplit
from zoneinfo import ZoneInfo
import json
import re
import subprocess

from PIL import Image
import requests


HERE = Path(__file__).resolve().parent
CAMERA = "https://lookout.jakota.de/"
NBS = "https://nbstds.met.no/thredds/"
PORT = "https://www.rostock-port.de/livecam"
DWD = "https://opendata.dwd.de/weather/webcam/Warnemuende-NW/"
CAMERAS = {"south": "cam-1778593910360", "north": "cam-1778589889831"}
LOCAL = ZoneInfo("Europe/Berlin")
K = 1024
INDEX_CAP = 128 * K
SAMPLE_CAP = 512 * K
TARGETS = {
    "9FF3": ("2026-12-05", "G4440918580-ASF", "S1C_IW_RAW__0SDV_20261205T170010_20261205T170042_010642_015480_9FF3"),
    "97AF": ("2026-12-06", "G4442585077-ASF", "S1D_IW_RAW__0SDV_20261206T165204_20261206T165236_005787_00B231_97AF"),
    "1CA6": ("2026-12-07", "G4442972009-ASF", "S1C_IW_RAW__0SDV_20261207T053211_20261207T053243_010664_015545_1CA6"),
}
FIRST_EXPOSURES = {
    "2026-12-06": {"south": "2026-12-05T08:12:29", "north": "2026-12-05T08:11:59"},
    "2026-12-07": {"south": "2026-12-06T08:13:29", "north": "2026-12-06T08:13:29"},
}


def read(url, limit, *, offset=None, direct=False):
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        headers["Range"] = f"bytes={offset}-{offset+limit-1}"
    with requests.Session() as session:
        session.auth = lambda req: req
        session.trust_env = not direct
        with session.get(url, stream=True, timeout=(7, 18), headers=headers) as response:
            span = response.headers.get("Content-Range")
            valid = response.status_code == 200 if offset is None else (
                response.status_code == 206 and re.fullmatch(rf"bytes {offset}-{offset+limit-1}/\d+", span or ""))
            if not valid:
                raise ValueError(f"Unexpected HTTP or Range response {response.status_code} and {span}")
            body = response.raw.read(limit if offset is not None else limit + 1, decode_content=True)
            if len(body) > limit or (offset is not None and len(body) != limit):
                raise ValueError("Public response exceeded the bounded read or is incomplete")
            return body, {"http": response.status_code, "bytes": len(body), "content_range": span,
                          "sha256": sha256(body).hexdigest(), "source": response.url.split("?", 1)[0]}


def media_url(video):
    body, receipt = read(CAMERA + f"api/public/videos/{video}/play-url", 4096)
    url = urljoin(CAMERA, json.loads(body)["url"])
    if urlsplit(url).netloc != urlsplit(CAMERA).netloc:
        raise ValueError("Public player moved to an unverified host")
    return url


def read_media(url, limit, offset):
    # Retry the same public object and explicit range after a temporary transport interruption.
    for direct in (True, False, True):
        try:
            return read(url, limit, offset=offset, direct=direct)
        except (requests.RequestException, ValueError):
            continue
    raise RuntimeError(f"Public MP4 range did not close after retry at {offset} with {limit} bytes")


def boxes(blob, start, end):
    while start + 8 <= end:
        size, kind = unpack_from(">I4s", blob, start)
        header = 8
        if size == 1:
            size = unpack_from(">Q", blob, start + 8)[0]
            header = 16
        if size == 0:
            size = end - start
        if size < header:
            raise ValueError("Invalid MP4 box length")
        yield kind, start + header, start + size
        start += size


def child(blob, parent, name):
    return next((a, b) for kind, a, b in boxes(blob, *parent) if kind == name)


def tab(blob, start, width):
    count = unpack_from(">I", blob, start + 4)[0]
    return [unpack_from(">" + "I" * width, blob, start + 8 + i * 4 * width) for i in range(count)]


def movie_index(blob):
    top = (0, len(blob))
    moov = child(blob, top, b"moov")
    mdia = child(blob, child(blob, moov, b"trak"), b"mdia")
    mdhd, _ = child(blob, mdia, b"mdhd")
    if blob[mdhd] != 0:
        raise ValueError("Unexpected media timestamp layout")
    scale, total = unpack_from(">II", blob, mdhd + 12)
    stbl = child(blob, child(blob, mdia, b"minf"), b"stbl")
    stsd, _ = child(blob, stbl, b"stsd")
    avc1 = child(blob, (stsd + 8, len(blob)), b"avc1")
    avcc, end = child(blob, (avc1[0] + 78, avc1[1]), b"avcC")
    configuration = blob[avcc:end]
    if len(configuration) < 8 or configuration[0] != 1:
        raise ValueError("Missing H.264 format setup")
    width = (configuration[4] & 3) + 1
    parameter_sets = []
    offset = 6
    for count in (configuration[5] & 31, None):
        if count is None:
            count = configuration[offset]
            offset += 1
        for _ in range(count):
            length = int.from_bytes(configuration[offset:offset + 2], "big")
            offset += 2
            parameter_sets.append(configuration[offset:offset + length])
            offset += length
    stsz, _ = child(blob, stbl, b"stsz")
    fixed, n = unpack_from(">II", blob, stsz + 4)
    if fixed:
        sizes = [fixed] * n
    else:
        sizes = list(unpack_from(f">{n}I", blob, stsz + 12))
    c, _ = child(blob, stbl, b"stco")
    chunk_offsets = [row[0] for row in tab(blob, c, 1)]
    c, _ = child(blob, stbl, b"stsc")
    chunk_counts = tab(blob, c, 3)
    c, _ = child(blob, stbl, b"stss")
    sync = [row[0] - 1 for row in tab(blob, c, 1)]
    c, _ = child(blob, stbl, b"stts")
    deltas = [delta for count, delta in tab(blob, c, 2) for _ in range(count)]
    offsets, pos, k = [], 0, 0
    for i, start in enumerate(chunk_offsets, start=1):
        if k + 1 < len(chunk_counts) and chunk_counts[k + 1][0] == i:
            k += 1
        for n_sample in range(chunk_counts[k][1]):
            offsets.append(start)
            start += sizes[pos + n_sample]
        pos += chunk_counts[k][1]
    if len(offsets) != len(sizes) or len(deltas) != len(sizes):
        raise ValueError("Incomplete video sample/chunk mapping")
    return {"duration_s": total / scale, "sizes": sizes, "offsets": offsets, "sync": sync,
            "parameter_sets": parameter_sets, "nalu_size_bytes": width,
            "fps": scale / deltas[0], "sample_count": len(sizes)}


def decode_frames(url, mp4, sample, count=1, step=1):
    start_offset = mp4["offsets"][sample]
    end_offset = mp4["offsets"][sample + count - 1] + mp4["sizes"][sample + count - 1]
    size = end_offset - start_offset
    if size > (SAMPLE_CAP if count == 1 else 5 * 1024**2):
        raise ValueError("Fixed video read exceeds read budget")
    content, receipt = read_media(url, size, start_offset)
    boundary = b"\x00\x00\x00\x01"
    parts = list(mp4["parameter_sets"])
    start = 0
    width = mp4["nalu_size_bytes"]
    while start + width < len(content):
        size = int.from_bytes(content[start:start + width], "big")
        start += width
        if not size or start + size > len(content):
            raise ValueError("Invalid NAL frame span")
        parts.append(content[start:start + size])
        start += size
    payload = boundary + boundary.join(parts)
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "h264", "-i", "pipe:0",
                             "-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0", "-f", "image2pipe",
                             "-vcodec", "mjpeg", "-q:v", "2", "-threads", "1", "pipe:1"],
                            input=payload, check=True, capture_output=True, timeout=15)
    pictures = []
    for segment in result.stdout.split(b"\xff\xd8"):
        if not segment:
            continue
        with Image.open(BytesIO(b"\xff\xd8" + segment)) as img:
            img.load()
            pictures.append(img.copy())
    if len(pictures) != (count - 1)//step + 1:
        raise ValueError(f"Decoded {len(pictures)} of {(count - 1)//step + 1} expected selected frames")
    frame = pictures[0]
    return pictures, receipt | {"width": frame.width, "height": frame.height,
                                "sample_index_zero_based": sample, "decode_count": count, "view_stride": step}


def decode_frame(url, mp4, sample):
    frames, receipt = decode_frames(url, mp4, sample)
    return frames[0], receipt


def public_recordings():
    result = {}
    for camera, identifier in CAMERAS.items():
        raw, rec = read(CAMERA + f"api/public/webcams/{identifier}/videos", 512 * K)
        rows = json.loads(raw)["videos"]
        chosen = {day: next((str(v["id"]), v["recordingDate"]) for v in rows if v["recordingDate"].startswith(day))
                  for day in FIRST_EXPOSURES}
        result[camera] = {"count": len(rows), "receipt": rec, "chosen": chosen}
    return result


def main():
    from datetime import timezone

    arg = ArgumentParser(description=__doc__)
    arg.add_argument("out", type=Path)
    arg.add_argument("--contact", type=Path, help="Temporary local contact sheet for blinded clock inspection")
    arg.add_argument("--near-97af", action="store_true", help="Re-read the 97AF adjacent camera frame group")
    args = arg.parse_args()
    if args.near_97af:
        video = "17966284425395461"
        url = media_url(video)
        header, header_receipt = read_media(url, INDEX_CAP, 0)
        movie = movie_index(header)
        pictures, group = decode_frames(url, movie, 3448, 33, step=3)
        if args.contact is not None:
            from PIL import ImageDraw

            sheet = Image.new("RGB", (1800, 441))
            label = ImageDraw.Draw(sheet)
            for j, frame in enumerate(pictures):
                x, y = j % 6 * 300, j // 6 * 147
                clock = frame.crop((0, frame.height - 28, 300, frame.height))
                frame.thumbnail((295, 115))
                sheet.paste(frame, (x, y))
                sheet.paste(clock, (x, y + 114))
                label.text((x + 230, y + 123), str(j), fill="yellow")
            sheet.save(args.contact)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump({"port_video_id": video, "index": header_receipt, "gop": group,
                       "computer_decoded_frames": len(pictures), "first_sample_zero_based": 3448}, handle, indent=2)
            handle.write("\n")
        return
    records = public_recordings()
    tasks = []
    acquisitions = {}
    for suffix, (day, id_, product) in TARGETS.items():
        data, receipt = read(f"https://cmr.earthdata.nasa.gov/search/concepts/{id_}.umm_json", 100 * K)
        metadata = json.loads(data)
        metadata = metadata.get("umm", metadata)
        times = metadata["TemporalExtent"]["RangeDateTime"]
        start = datetime.fromisoformat(times["BeginningDateTime"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(times["EndingDateTime"].replace("Z", "+00:00"))
        archive = f"{NBS}fileServer/nbsArchive/{product[:3]}/{day.replace('-', '/')}/IW/{product}.zip"
        transport = {"source": archive, "verified_zip_signature": False}
        for direct in (True, False):
            try:
                sig, receipt_transport = read(archive, 4, offset=0, direct=direct)
                if sig != b"PK\x03\x04":
                    raise ValueError("Official byte range did not deliver a ZIP signature")
                transport = receipt_transport | {"verified_zip_signature": True}
                break
            except (requests.RequestException, ValueError) as error:
                transport.setdefault("attempt_errors", []).append(str(error).split("?")[0])
        acquisitions[suffix] = {"name": product, "start_utc": start.isoformat(), "end_utc": end.isoformat(),
                                "asf_receipt": receipt, "nbs_archive": transport}
        target = start + (end - start) / 2
        archive_day = (target.astimezone(LOCAL).date() + timedelta(days=target.astimezone(LOCAL).hour >= 9)).isoformat()
        tasks.extend((suffix, direction, records[direction]["chosen"][archive_day], target,
                    FIRST_EXPOSURES[archive_day][direction]) for direction in CAMERAS)

    def take(row):
        suffix, direction, (video, date), target, opening = row
        url = media_url(video)
        head, index_read = read_media(url, INDEX_CAP, 0)
        mp4 = movie_index(head)
        first = datetime.fromisoformat(opening).replace(tzinfo=LOCAL)
        center = (target - first).total_seconds() / 30
        hit = min(range(len(mp4["sync"])), key=lambda k: abs(mp4["sync"][k] - center))
        samples = sorted({0, *mp4["sync"][max(0, hit-1):hit+2], mp4["sync"][-1]})
        frames = [decode_frame(url, mp4, s) for s in samples]
        assumed_time = [(first + timedelta(seconds=s * 30)).astimezone(timezone.utc).isoformat() for s in samples]
        abstract = {"suffix": suffix, "direction": direction, "video_id": video, "record_index_time": date,
                    "nominal_30s_guesses_utc": assumed_time, "index": index_read, "fps": mp4["fps"],
                    "duration_s": mp4["duration_s"], "sample_count": mp4["sample_count"],
                    "keyframe_reads": [receipt for _, receipt in frames],
                    "proven_clock_times": "Require manual reading of each pixels' overlay"}
        return abstract, [frame for frame, _ in frames]

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(take, tasks))
    if args.contact is not None:
        from PIL import ImageDraw

        sheet = Image.new("RGB", (1375, len(outcomes) * 180))
        label = ImageDraw.Draw(sheet)
        for i, (row, frames) in enumerate(outcomes):
            label.text((0, 180*i), row["suffix"] + " " + row["direction"], fill="white")
            for j, (frame, spec) in enumerate(zip(frames, row["keyframe_reads"], strict=True)):
                origin = (j * 275, 180*i + 18)
                clock = frame.crop((0, frame.height - 30, 330, frame.height))
                frame.thumbnail((260, 130))
                sheet.paste(frame, origin)
                sheet.paste(clock.crop((0, 0, 270, 30)), (origin[0], origin[1]+130))
                label.text((origin[0]+190, origin[1]+146), f"[{spec['sample_index_zero_based']}]", fill="yellow")
        sheet.save(args.contact)
    outcome = {"source": PORT, "camera_archive_metadata": records, "RAW_footprint_metadata": acquisitions,
               "frames": [row for row, _ in outcomes], "engineering_admitted_area_km2": 0}
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(outcome, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

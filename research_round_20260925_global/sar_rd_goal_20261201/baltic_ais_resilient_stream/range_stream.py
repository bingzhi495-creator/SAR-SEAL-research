"""Decode a single public Danish AIS day prefix with resumable bounded Range reads."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import Event, Lock, local
from time import monotonic, sleep
import zlib

import requests

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "baltic_july_ais_actual_prefix"
sys.path.insert(0, str(PREVIOUS))
from prefix import Counts, ETAG, PRIOR, SIZE

STEM = "aisdk-2025-07-24.zip"
SOURCE_URLS = (
    "https://s3-eu-central-1.amazonaws.com/aisdata.ais.dk/" + STEM,
    "https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/" + STEM,
    "https://s3.dualstack.eu-central-1.amazonaws.com/aisdata.ais.dk/" + STEM,
)
CAP = 150 * 1024**2
TTL = 900
SLOT = 128 * 1024
WORKERS = 24
LOOKAHEAD = 72
MIN_BODY = 16 * 1024


@dataclass
class Span:
    first: int
    data: bytearray = field(default_factory=bytearray, repr=False)
    next_limit: int = 64 * 1024
    path_index: int = 0
    calls: int = 0
    passes: int = 0


class ExactTransport:
    def __init__(self, limit):
        self.limit = limit
        self.stop = Event()
        self.lock = Lock()
        self.threads = local()
        self.accepted = 0
        self.requests = 0
        self.resumptions = 0
        self.complete_subranges = 0
        self.failures = {}
        self.by_endpoint = dict.fromkeys(SOURCE_URLS, 0)

    def error(self, key):
        with self.lock:
            self.failures[key] = self.failures.get(key, 0) + 1

    def get(self, slot):
        if slot.first % SLOT != 0 or slot.first < 0 or slot.first + SLOT > CAP:
            raise ValueError("Unregistered archive request boundary")
        if not hasattr(self.threads, "session"):
            self.threads.session = requests.Session()
            self.threads.session.trust_env = False
        session = self.threads.session
        slot.passes += 1
        for _ in range(6):
            left = self.limit - monotonic()
            if self.stop.is_set() or left <= 2 or len(slot.data) == SLOT:
                break
            size = min(slot.next_limit, SLOT - len(slot.data))
            start = slot.first + len(slot.data)
            end = start + size - 1
            remote = SOURCE_URLS[slot.path_index % len(SOURCE_URLS)]
            byte_range = f"{start}-{end}"
            hdr = {"Range": "bytes=" + byte_range, "If-Match": ETAG,
                   "Accept-Encoding": "identity", "Cache-Control": "no-cache"}
            old_size = len(slot.data)
            started = monotonic()
            slot.calls += 1
            with self.lock:
                self.requests += 1
                self.resumptions += int(slot.calls > 1)
            try:
                with session.get(remote, params={"research_range": byte_range}, headers=hdr, stream=True,
                                 timeout=(min(5, left), min(9, left)), allow_redirects=False) as response:
                    expected = (206, f"bytes {byte_range}/{SIZE}", ETAG, str(size))
                    actual = (response.status_code, response.headers.get("Content-Range"),
                              response.headers.get("ETag"), response.headers.get("Content-Length"))
                    if actual != expected:
                        self.error(f"HTTP_or_range_{response.status_code}")
                    else:
                        for block in response.iter_content(4096):
                            if self.stop.is_set() or monotonic() >= self.limit:
                                break
                            if len(slot.data) - old_size + len(block) > size:
                                raise ValueError("Range response exceeded the verified end")
                            slot.data.extend(block)
                            with self.lock:
                                self.accepted += len(block)
                                self.by_endpoint[remote] += len(block)
                            if len(slot.data)-old_size == size:
                                break
            except requests.RequestException as error:
                self.error(type(error).__name__)
            if len(slot.data)-old_size == size:
                with self.lock:
                    self.complete_subranges += 1
                if monotonic()-started < 2.5:
                    slot.next_limit = min(SLOT, slot.next_limit*2)
            else:
                slot.path_index += 1
                slot.next_limit = max(MIN_BODY, slot.next_limit//2)
        return slot


def run(worker_count):
    previous = json.loads(PRIOR.read_bytes())
    if previous["official_ZIP_prefix"]["etag"] != ETAG or previous["official_ZIP_prefix"]["range"].split("/")[-1] != str(SIZE):
        raise ValueError("Danish archive identity has drifted from the verified prior")
    origin = monotonic()
    transfer = ExactTransport(origin + TTL)
    count = Counts(previous["nominal_CMR"])
    finished = {}
    waiting = {}
    recycle = []
    next_offset = 0
    best = 0
    reason = "accepted_prefix_cap"
    progress = []
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        try:
            while count.compressed < CAP:
                if monotonic() >= transfer.limit:
                    reason = "time_limit"
                    break
                while count.compressed in finished:
                    slot = finished.pop(count.compressed)
                    count.block(bytes(slot.data))
                    if count.compressed - best >= 4 * 1024**2:
                        best = count.compressed
                        mark = dict(inflated=best, accepted=transfer.accepted,
                                    last=count.last.decode("ascii"), seconds=round(monotonic()-origin,3))
                        progress.append(mark)
                        print("PROGRESS",json.dumps(mark),flush=True)
                if count.reached():
                    reason = "observed_post_window_target"
                    break
                if count.compressed == CAP:
                    break
                # Keep every read within a finite lead window. Prioritize any unfinished spans.
                while len(waiting) < worker_count:
                    if recycle:
                        slot = recycle.pop(0)
                    elif next_offset < min(CAP, count.compressed + LOOKAHEAD*SLOT):
                        slot = Span(next_offset, path_index=(next_offset//SLOT)%len(SOURCE_URLS))
                        next_offset += SLOT
                    else:
                        break
                    waiting[pool.submit(transfer.get, slot)] = slot
                if not waiting:
                    reason = "no_remaining_spans"
                    break
                done, _ = wait(waiting, timeout=1, return_when=FIRST_COMPLETED)
                for job in done:
                    slot = waiting.pop(job)
                    job.result()
                    if len(slot.data)==SLOT:
                        finished[slot.first]=slot
                    else:
                        recycle.append(slot)
                recycle.sort(key=lambda x:x.first)
        except (ValueError, zlib.error) as error:
            reason = f"{type(error).__name__}: {error}"
        finally:
            transfer.stop.set()
            for job in waiting:
                job.cancel()
    observation = count.result()
    midpoint = count.center
    target = {}
    first_time = observation["earliest_reported_time"]
    last_time = observation["latest_reported_time"]
    if first_time and last_time:
        from datetime import datetime, timedelta
        first = datetime.fromisoformat(first_time.replace("Z","+00:00"))
        last = datetime.fromisoformat(last_time.replace("Z","+00:00"))
        for name,d in (("30s",30),("60s",60),("180s",180)):
            margin = timedelta(seconds=d)
            target[name] = dict(overlaps_prefix_time_extrema=first <= midpoint+margin and last >= midpoint-margin,
                                straddled_by_prefix_time_extrema=first <= midpoint-margin and last >= midpoint+margin)
    if transfer.accepted > CAP or count.compressed > transfer.accepted or next_offset > CAP:
        raise ValueError("Actual range acceptance exceeded a hard prefix constraint")
    return dict(status=reason, elapsed_seconds=round(monotonic()-origin,3), granule=previous["granule"],
                etag=ETAG, object_total_bytes=SIZE, observed_prefix_not_complete=True,
                accepted_cap_bytes=CAP, time_limit_seconds=TTL, target_windows=target,
                transfer=dict(worker_count=worker_count, slot_bytes=SLOT, lookahead_slots=LOOKAHEAD,
                    requests=transfer.requests, resumed_requests=transfer.resumptions,
                    accepted_body_bytes=transfer.accepted, accepted_bytes_by_public_endpoint=transfer.by_endpoint,
                    complete_subranges=transfer.complete_subranges, attempted_upper_offset=next_offset,
                    error_counts=transfer.failures), progress_markers=progress, observation=observation,
                prior_receipt_sha256=sha256(PRIOR.read_bytes()).hexdigest(),
                scored_confirmatory=False, individual_rows_written=0, waveform_read_bytes=0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(12,33),default=WORKERS)
    parser.add_argument("--output",type=Path,default=HERE/"result.json")
    args=parser.parse_args()
    receipt=run(args.workers)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(receipt,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("FINAL",json.dumps(receipt,allow_nan=False),flush=True)


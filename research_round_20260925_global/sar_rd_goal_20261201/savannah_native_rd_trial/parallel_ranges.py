"""Read exact ETag-bound public Capella ranges without retaining raw payload."""
from concurrent.futures import ThreadPoolExecutor
import re
import threading
from urllib.parse import urlparse

import requests
from urllib3.exceptions import HTTPError as TransportError


class ParallelPhase:
    def __init__(self, url, cap):
        p = urlparse(url)
        if p.scheme != "https" or p.netloc != "capella-open-data.s3.us-west-2.amazonaws.com" or p.query:
            raise ValueError("Use the anonymous official Capella object")
        self.url = url
        self.cap = cap
        self.etag = self.size = None
        self.total_read = self.reserved = 0
        self.chunk_size = 128 << 10
        self.workers = 16
        self.mutex = threading.Lock()
        self.clients = []
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=self.workers)

    def get_exact(self, interval):
        start, length = interval
        stop = start + length - 1
        if not hasattr(self.local, "client"):
            self.local.client = requests.Session()
            self.local.client.trust_env = False
            with self.mutex:
                self.clients.append(self.local.client)
        client = self.local.client
        headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        for attempt in range(3):
            with self.mutex:
                if self.reserved + length > self.cap:
                    raise ValueError("Reserved transfer across all attempts exceeds the cap")
                self.reserved += length
            try:
                with client.get(self.url, headers=headers, timeout=(10, 25),
                                allow_redirects=False, stream=True) as response:
                    response.raise_for_status()
                    exact = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not exact or (start, stop) != tuple(map(int, exact.groups()[:2])):
                        raise ValueError("Expected exact HTTP 206 range")
                    size, tag = int(exact[3]), response.headers.get("ETag")
                    if not tag or size <= stop or (self.etag and (self.etag, self.size) != (tag, size)):
                        raise ValueError("Archive identity changed")
                    raw = response.raw.read(length + 1)
                    if len(raw) != length:
                        raise ValueError("Archive body does not match stated interval")
                with self.mutex:
                    self.etag, self.size = tag, size
                    self.total_read += length
                return raw
            except (requests.RequestException, TransportError):
                if attempt == 2:
                    raise
        raise AssertionError("Unreachable range retry state")

    def part(self, start, amount):
        if start < 0 or amount <= 0 or self.reserved+amount > self.cap:
            raise ValueError("Requested interval is outside the byte budget")
        if self.etag is None or amount <= self.chunk_size:
            return self.get_exact((start, amount))
        intervals = [(a, min(self.chunk_size, start+amount-a))
                     for a in range(start, start+amount, self.chunk_size)]
        return b"".join(self.pool.map(self.get_exact, intervals))

    def close(self):
        self.pool.shutdown(wait=True)
        for session in self.clients:
            session.close()


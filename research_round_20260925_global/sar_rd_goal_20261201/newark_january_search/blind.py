"""Reuse the existing radar pipeline while bounding and recording all remote source ranges."""
from argparse import Namespace
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
from threading import Lock,Thread
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
D=HERE.parents[1]
P=Path("E:/SAR/seal/research_notes/sar_rd_goal_20261201")
sys.path[:0]=[str(P/"denmark_sar_teacher/private/geodeps"),str(P/"tools_local"),str(HERE.parent/"phase_history_rd")]
import plane,sample,water
DATA=D/HERE.name


class CachedSource(sample.PublicFile):
    def __init__(self,url):
        super().__init__(url)
        self.folder=DATA/("gec_ranges" if url.endswith(".tif") else "cphd_ranges")
        self.folder.mkdir(parents=True,exist_ok=True)
        self.max_bytes=(12 if url.endswith(".tif") else 36)*1024**2
        self.lock=Lock()

    def part(self,start,amount):
        with self.lock:
            f=self.folder/f"{start}_{amount}.bin";info=self.folder/"object.json"
            if info.exists():
                meta=json.loads(info.read_bytes())
                assert meta["url"]==self.url
                self.size,self.etag=meta["size"],meta["etag"]
            if f.is_file():
                out=f.read_bytes()
                assert len(out)==amount
                self.total_read+=amount
                return out
            assert sum(x.stat().st_size for x in self.folder.glob("*.bin"))+amount<=self.max_bytes
            out=super().part(start,amount)
            f.write_bytes(out)
            info.write_text(json.dumps(dict(url=self.url,size=self.size,etag=self.etag)),encoding="utf8")
            return out


@contextmanager
def local_ranged_gec(url):
    remote=CachedSource(url)
    remote.part(0,1)
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            if self.path!="/official.tif":
                self.send_error(404);return
            self.send_response(200);self.send_header("Accept-Ranges","bytes");self.send_header("Content-Length",str(remote.size));self.end_headers()
        def do_GET(self):
            if self.path!="/official.tif":
                self.send_error(404);return
            m=re.fullmatch(r"bytes=(\d+)-(\d+)",self.headers.get("Range",""))
            if not m:
                self.send_error(416);return
            lo,hi=map(int,m.groups());hi=min(hi,remote.size-1)
            buf=remote.part(lo,hi-lo+1)
            self.send_response(206);self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Range",f"bytes {lo}-{hi}/{remote.size}")
            self.send_header("Content-Length",str(len(buf)));self.end_headers();self.wfile.write(buf)
        def log_message(self,*args):
            pass
    http=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    worker=Thread(target=http.serve_forever,daemon=True);worker.start()
    try:
        yield f"http://127.0.0.1:{http.server_address[1]}/official.tif"
    finally:
        http.shutdown();http.server_close();remote.close();worker.join()


def run():
    meta=json.loads((HERE.parent/"newark_january_reference/radar.json").read_bytes())
    assert meta["start_utc"].startswith("2025-01-23") and meta["equal_core_name_and_start"]
    DATA.mkdir(exist_ok=True)
    cache=DATA/"plane_cache.npz"
    with local_ranged_gec(meta["GEC"]) as gec,patch.object(plane,"PublicFile",CachedSource),redirect_stdout(io.StringIO()):
        plane.main(Namespace(url=meta["CPHD"],gec=gec,out=HERE/"plane.json",spacing=24.,cache=cache))
    water.lock(Namespace(plane=cache,out=HERE/"blind.json",output_dir=DATA,water_cache=D/"newark_phase_history",
              counties=("34013","34017","34039","36085"),epsg=32618))
    lock=json.loads((HERE/"blind.json").read_bytes())["positions_sha256"]
    assert sha256((DATA/"water_blind.npz").read_bytes()).hexdigest()==lock
    n={key:sum(x.stat().st_size for x in (DATA/key).glob("*.bin")) for key in ("gec_ranges","cphd_ranges")}
    # Each range is checked for exact byte count and object ETag, previously cached hydro is reused.
    (HERE/"source_bytes.json").write_text(json.dumps(n,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()

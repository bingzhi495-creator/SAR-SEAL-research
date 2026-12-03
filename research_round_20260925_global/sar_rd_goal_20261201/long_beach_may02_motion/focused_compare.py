"""Post-hoc same-area GEC comparison for the already measured May 2 capture."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys
from threading import Lock, Thread

import numpy as np
from pyproj import Transformer
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"public_motion_rd_transfer"))
from measure import CHANNELS, MemoryPhaseFile, alerts, geometry, metadata, read, save
from plane import focused_overview
from score_motion import daily_rows, match, references, stamp

CAP = 12 << 20


@contextmanager
def geotiff_ranges(url):
    remote = MemoryPhaseFile(url)
    rows = {}
    mutex = Lock()
    remote.part(0,1)
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            if self.path != "/public.tif":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Length",str(remote.size))
            self.end_headers()

        def do_GET(self):
            bounds = re.fullmatch(r"bytes=(\d+)-(\d+)",self.headers.get("Range",""))
            if self.path != "/public.tif" or bounds is None:
                self.send_error(416)
                return
            first, end = map(int,bounds.groups())
            end = min(end,remote.size-1)
            key = first,end
            if first > end:
                self.send_error(416)
                return
            with mutex:
                if key not in rows:
                    n = end-first+1
                    if remote.total_read + n > CAP:
                        self.send_error(413,"Overview range budget exhausted")
                        return
                    rows[key] = remote.part(first,n)
            blob = rows[key]
            self.send_response(206)
            self.send_header("Accept-Ranges","bytes")
            self.send_header("Content-Range",f"bytes {first}-{end}/{remote.size}")
            self.send_header("Content-Length",str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self,*args):
            pass

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    worker=Thread(target=server.serve_forever,daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/public.tif",remote
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
        remote.close()


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def full_ranks(ll, calls, trans):
    def capacity(k):
        return match(ll,calls[:k],trans)["120"]["matches"]
    total=capacity(len(calls))
    increments=[]
    for n in range(1,total+1):
        low,high=1,len(calls)
        while low<high:
            mid=(low+high)//2
            if capacity(mid) >= n:
                high=mid
            else:
                low=mid+1
        increments.append(low)
    return dict(available_matched=total, first_prefix_for_each_hit=increments)


def run(project,scratch):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum, score_grid

    spec=read(HERE/"source.json")
    lock=read(HERE/"lock.json")
    base=scratch/"locked_alerts.npz"
    assert sha(base)==lock["locked_npz_sha256"]
    with np.load(base,allow_pickle=False) as a:
        region=shapely.from_wkb(a["domain_wkb"].tobytes())
        rd={arm:a[arm] for arm in CHANNELS}
    source=MemoryPhaseFile(spec["CPHD"])
    try:
        xyz,_,plane=geometry(metadata(source)[1])
        assert source.etag==lock["source_etag"]
        cphd_metadata_bytes=source.total_read
    finally:
        source.close()
    transform=Transformer.from_crs(4978,spec["epsg"],always_xy=True)
    xx,yy,_=transform.transform(*np.moveaxis(xyz,-1,0))
    xy=np.stack((xx,yy),axis=-1)
    core=plane & shapely.intersects_xy(region,xx,yy)
    assert int(core.sum())==lock["common_look_cells"], int(core.sum())
    with geotiff_ranges(spec["GEC"]) as (url,remote):
        power,overview=focused_overview(url,xyz)
        gec_receipt=dict(source_bytes_read=remote.total_read,object_etag=remote.etag,
                         object_size=remote.size,ranges_in_memory=True)
    valid=core & np.isfinite(power) & (power > 0.)
    background=ring_sum(valid.astype("i4"))
    field=score_grid(power,valid,valid & (background >= 36),background)
    usable=np.isfinite(field)
    proposals=alerts(field,usable,xy)
    assert shapely.intersects_xy(region, *proposals[:,1:].T).all()
    digest=sha256(proposals.astype("<f8").tobytes()).hexdigest()
    verification=dict(gec=gec_receipt,overview=overview, aligned_RD_domain_cells=int(core.sum()),
          valid_GEC_cells=int(valid.sum()), usable_GEC_score_cells=int(usable.sum()),
          radar_metadata_bytes=cphd_metadata_bytes, geocoded_ranking_sha256=digest,
          source_radar_lock_sha256=sha(HERE/"lock.json"), precise_report_positions_used_before_GEC_lock=False,
          after_main_aggregate_result_exploratory=True, formal_confirmation_scored=False)
    save(HERE/"focused_lock.json",verification)

    to_geo=Transformer.from_crs(spec["epsg"],4326,always_xy=True)
    to_xy=Transformer.from_crs(4326,spec["epsg"],always_xy=True)
    bounds=to_geo.transform_bounds(*region.bounds,densify_pts=21)
    center=tuple(map(stamp,lock["windows"][1]["transmit_utc"]))
    duration=tuple(map(stamp,read(HERE/"native_clock.json")["transmit_utc"]))
    raw,receipt=daily_rows(spec["day"],center[1],bounds)
    expected=read(HERE/"results.json")
    assert receipt==expected["archive"]
    reports=references(raw,center,duration)
    results={}
    for label,known in reports.items():
        ll=np.asarray(known).reshape(-1,2)
        samples=ll[shapely.intersects_xy(region,*to_xy.transform(*ll.T))]
        assert len(samples)==expected["groups"][label]["scored"]
        results[label]=dict(scored=len(samples),top5=match(samples,proposals[:5],to_geo),
                top20=match(samples,proposals[:20],to_geo),
                z4=match(samples,proposals[proposals[:,0] >= 4],to_geo),
                reach_120={k:full_ranks(samples,v,to_geo) for k,v in {**rd,"gec":proposals}.items()})
    save(HERE/"focused_results.json",dict(scored_groups=results, matches_use_ordinary_RD_experiment_support_polygon=True,
        focused_lock_sha256=sha(HERE/"focused_lock.json"), proposed_peaks=len(proposals),
        no_complete_true_precision_or_area_false_alarm_rate=True, formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("scratch",type=Path)
    a=p.parse_args()
    run(a.project,a.scratch)
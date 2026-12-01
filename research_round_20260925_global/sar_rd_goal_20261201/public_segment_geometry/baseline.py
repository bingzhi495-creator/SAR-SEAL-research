"""Audit only measured-echo array metadata and per-pulse acquisition headers."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import numpy as np

OUT=Path(__file__).resolve().parent
LOCAL=OUT/"private"
BUCKET="ESA-philab/RFInject-v1-L0"
PRODUCT="S1A_IW_RAW__0SDV_20240403T052434_20240403T052507_053265_0674B9_C1E0"
ZARR="s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr"
BASE="https://huggingface.co/buckets/"+BUCKET+"/resolve/"+ZARR+"/"
EPOCH=datetime(1980,1,6,tzinfo=timezone.utc)


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={"User-Agent":"Historical-public-SAR-audit/1"}),timeout=35) as f:
                return json.load(f)
        except OSError:
            if attempt==3:
                raise


def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")


def utc(gps):
    return (EPOCH+timedelta(seconds=gps-18)).isoformat(timespec="microseconds")


def scan(i):
    prefix=BASE+"burst_"+str(i)+"/"
    md=fetch(prefix+"zarr.json")["attributes"]["metadata"]
    meta=fetch(prefix+"echo/zarr.json")
    times=np.array([p["coarse_time"]+p["fine_time"] for p in md])
    swaths={p["swath_number"] for p in md}
    assert len(swaths)==1 and swaths.issubset({10,11,12})
    assert all(p["signal_type"]==0 and p["sync_marker_valid"] and p["samples_per_line"]==meta["shape"][1] for p in md)
    assert len(md)==meta["shape"][0] and (np.diff(times)>0).all()
    interval=np.array([p["pri"] for p in md])
    rank=np.array([p["rank"] for p in md])
    swst=np.array([p["swst"] for p in md])
    swl=np.array([p["swl"] for p in md])
    # Instrument window only. The actual focused grid includes processor timing corrections.
    delay=rank*interval+swst
    distance=299792.458/2
    return dict(index=i,echo_shape=meta["shape"],dtype=meta["data_type"],swath="IW"+str(swaths.pop()-9),
                utc_first=utc(times[0]),utc_last=utc(times[-1]),observed_duration_s=float(times[-1]-times[0]),
                pri_s=float(np.median(interval)), max_step_in_PRI=float(np.max(np.diff(times)/interval[:-1])),
                nominal_window_slant_km=[float(min(delay)*distance),float(max(delay+swl)*distance)],
                instrument_ref="rank*PRI + SWST; upper bound adds SWL")


def main():
    headers=fetch(BASE+"zarr.json")["attributes"]
    assert headers["l0_name"]==PRODUCT
    listing=fetch("https://huggingface.co/api/buckets/"+BUCKET+"/tree/"+ZARR+"?"+urlencode({"recursive":"false","limit":100}))
    ids=sorted(int(r["path"].rsplit("_",1)[-1]) for r in listing if r["type"]=="directory" and "/burst_" in r["path"])
    assert ids==list(range(36))
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(scan,ids))
    save(LOCAL/"instrument.json",rows)
    for a,b in zip(rows,rows[1:]):
        assert a["utc_last"]<b["utc_first"]
    def bounds(xs):
        return [min(xs),max(xs)]
    by={}
    for name in ("IW1","IW2","IW3"):
        group=[r for r in rows if r["swath"]==name]
        by[name]=dict(bursts=len(group),lines=sum(r["echo_shape"][0] for r in group),
                      lines_per_burst=bounds([r["echo_shape"][0] for r in group]),
                      range_samples=bounds([r["echo_shape"][1] for r in group]),
                      seconds_per_burst=bounds([r["observed_duration_s"] for r in group]),
                      nominal_instrument_range_km=[min(r["nominal_window_slant_km"][0] for r in group),max(r["nominal_window_slant_km"][1] for r in group)])
    save(OUT/"baseline.json",dict(source_product=PRODUCT,zarr=ZARR,bursts=len(rows),channels=["VH"],
         first_utc=rows[0]["utc_first"],last_utc=rows[-1]["utc_last"],total_pulse_lines=sum(r["echo_shape"][0] for r in rows),
         extreme_pulse_step_in_pri=max(r["max_step_in_PRI"] for r in rows),per_swath=by))


if __name__=="__main__":
    main()

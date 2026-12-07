"""Read a valid CAB1 native window spanning contiguous archived pulse objects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import FunctionType

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"manche_cab1_secmar_beam_support"
BASE = runpy.run_path(str(PARENT/"beam.py"))
N = BASE["N"]


def merge_window(header, stored, start, low, stop, n):
    height, width = header["cy"],header["cx"]
    rows = []
    for i in range(start//height,(start+n-1)//height+1):
        first = max(start-i*height,0)
        last = min(start+n-i*height,height)
        columns = range(low//width,(stop-1)//width+1)
        complete = np.hstack([stored[i,j][first:last] for j in columns])
        left = low - columns.start*width
        rows.append(complete[:,left:left+stop-low])
    joined = np.concatenate(rows,axis=0)
    assert joined.shape == (n,stop-low)
    return joined


def run(cache):
    h,t,edge,hdr = BASE["get_headers"](19)
    c = BASE["BLIND"]["cfg"]()
    old = json.loads((PARENT/"receipt.json").read_bytes())
    chosen, = [s for s in old["sites"] if s["group"]==19]
    assert chosen["compatible_pulses_in_burst"]==114 and chosen["chosen_64"] is None
    cases, references = BASE["load_cases"](cache)
    point, = [op for group,op in cases if group==19]
    reference, = [r for r in references if r["group"]==19]
    function = BASE["stable_geometry"]
    def choose(clearance, edges, chunk, n):
        return BASE["choose_window"](clearance,edges,len(clearance),n)

    # The geometry code uses the actual chunk only for storage containment.
    # Keep the real chunk layout when fetching data below.
    without_chunk = FunctionType(function.__code__,function.__globals__ | {"choose_window":choose})
    geometry, requested = without_chunk(c,h|{"cy":len(t)},(t,edge),point,19,reference)
    assert geometry["compatible_pulses_in_burst"]==chosen["compatible_pulses_in_burst"]
    assert requested is not None
    start, low, high, length = requested
    stop = high+length
    assert np.all(edge[start:start+N-1])
    rows = range(start//h["cy"],(start+N-1)//h["cy"]+1)
    cols = range(low//h["cx"],(stop-1)//h["cx"]+1)
    assert len(rows)>1
    need = {(r,k) for r in rows for k in cols}
    sizes, listing = BASE["FIXED"]["listings"](h)
    assert sum(sizes[k] for k in need) <= 4_200_000
    objects, proofs = BASE["FIXED"]["waveforms"](h,need,sizes)
    iq = merge_window(h,objects,start,low,stop,N).astype(np.complex128)
    assert np.isfinite(iq).all()
    t = np.arange(length)/c["fs"]
    header = h["p"]
    chirp = np.exp(2j*np.pi*(header["tx_pulse_start_freq"]*t+.5*header["tx_ramp_rate"]*t*t))/np.sqrt(length)
    matched = BASE["fftconvolve"](iq,chirp[::-1].conj()[None,:],axes=1,mode="valid")
    aligned = matched * np.hanning(N)[:,None]
    rd = np.fft.fftshift(np.fft.fft(aligned,axis=0,norm="ortho"),axes=0)
    points = ((0,0),(N//2,matched.shape[1]//2),(N-1,matched.shape[1]-1))
    first = max(abs(matched[i,j]-np.vdot(chirp,iq[i,j:j+length])) for i,j in points)/np.abs(matched).max()
    second = max(abs(rd[i,j]-np.dot(np.exp(-2j*np.pi*(i-N//2)*np.arange(N)/N),aligned[:,j])/np.sqrt(N))
                 for i,j in points)/np.abs(rd).max()
    assert max(first,second)<2e-12 and np.isfinite(rd).all()
    return dict(geometry=geometry, pulse_storage_row_block_indexes=list(rows), range_storage_col_blocks=list(cols),
        chirp_samples=length, native_rd_shape=list(rd.shape), real_nonzero_IQ=int(np.count_nonzero(iq)),
        direct_relative_errors=[float(first),float(second)], science_echo_bytes=sum(r["bytes"] for r in proofs),
        science_read_receipts=proofs, zarr_listing=listing, actual_headers=hdr, beam_edges_deg=c["beam"],
        occupied_event_ship_verified=False, formal_scored_area_km2=0, previous_receipt_sha256=sha256((PARENT/"receipt.json").read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(run(args.cache),indent=2,allow_nan=False)+"\n").encode("utf8")
    f = HERE/"receipt.json"
    if args.verify:
        assert payload==f.read_bytes()
    else:
        with f.open("xb") as out:out.write(payload)


if __name__=="__main__":
    main()

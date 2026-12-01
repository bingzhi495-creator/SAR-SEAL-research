"""Read the next chronologically occurring complete civilian IW3 baseline echo and range-compress it."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
import zstandard

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from acquire import HUB, read, save


def main(group=4, directory=LOCAL, report=None, metadata_directory=None):
    obj=f"burst_{group}/"
    directory.mkdir(parents=True,exist_ok=True)
    if report is None:
        report=HERE/"intake.json"
    def metadata(name):
        if metadata_directory is not None:
            path = metadata_directory / ("archive_" + name.replace("/", "_"))
            return json.loads(path.read_bytes())
        return json.loads(read(HUB+obj+name))

    meta=metadata("echo/zarr.json")
    rows=metadata("zarr.json")["attributes"]["metadata"]
    nrow,ncol=meta["shape"]
    assert meta["data_type"]=="complex64" and nrow==len(rows)==1410
    assert all(p["swath_number"]==12 and p["signal_type"]==0 and p["sync_marker_valid"] and not p["error_flag"] and p["samples_per_line"]==ncol for p in rows)
    assert np.all(np.diff([p["pri_count"] for p in rows])==1)
    keys=("coarse_time","fine_time","pri","rank","swst","swl","range_decimation","tx_pulse_length","samples_per_line",
          "swath_number","tx_ramp_rate","tx_pulse_start_freq","azimuth_beam_address")
    save(directory/"timing.json",[{k:p[k] for k in keys} for p in rows])
    h,w=meta["chunk_grid"]["configuration"]["chunk_shape"]
    assert [v["name"] for v in meta["codecs"]]==["bytes","zstd"] and meta["codecs"][0]["configuration"]["endian"]=="little"
    p=rows[0]
    assert all(all(v[k]==p[k] for k in ("pri","rank","swst","range_decimation","tx_pulse_length","tx_ramp_rate","tx_pulse_start_freq")) for v in rows)
    assert p["range_decimation"]==9
    fs=4*37.53472224e6*5/16
    chirp_length=round(fs*p["tx_pulse_length"])
    t=np.arange(chirp_length)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype(np.complex64)
    rc_path=directory/"native_rc.npy"
    if rc_path.exists() and report.exists():
        assert np.load(rc_path,mmap_mode="r").shape==(nrow,ncol-chirp_length+1)
        return
    rc=np.lib.format.open_memmap(directory/"native_rc.partial.npy",mode="w+",dtype=np.complex64,shape=(nrow,ncol-chirp_length+1))
    chunks=directory/"echo_chunks"
    chunks.mkdir(exist_ok=True)
    def block(key):
        i,j=key
        file=chunks/f"{i}_{j}.bin"
        if not file.exists():
            body=read(HUB+obj+f"echo/c/{i}/{j}")
            temp=file.with_suffix(".tmp")
            temp.write_bytes(body)
            temp.replace(file)
        b=file.read_bytes()
        return i,j,np.frombuffer(zstandard.ZstdDecompressor().decompress(b,max_output_size=h*w*8),dtype="<c8").reshape(h,w)
    ncolumns=(ncol+w-1)//w
    direct=0.
    peak=0.
    with ThreadPoolExecutor(8) as ex:
        for i in range((nrow+h-1)//h):
            height=min(h,nrow-i*h)
            stripe=np.zeros((height,ncol),np.complex64)
            for _,j,a in ex.map(block,[(i,j) for j in range(ncolumns)]):
                width=min(w,ncol-j*w)
                stripe[:,j*w:j*w+width]=a[:height,:width]
            out=fftconvolve(stripe,replica[::-1].conj()[None,:],mode="valid",axes=1)/np.linalg.norm(replica)
            assert np.isfinite(out).all()
            col=out.shape[1]//2
            check=np.vdot(replica.astype(np.complex128),stripe[0,col:col+len(replica)].astype(np.complex128))/np.linalg.norm(replica)
            direct=max(direct,abs(check-out[0,col]))
            peak=max(peak,float(np.abs(out).max()))
            rc[i*h:i*h+height]=out
    assert direct/peak<1e-5
    rc.flush()
    del rc
    (directory/"native_rc.partial.npy").replace(rc_path)
    save(report,dict(group=group,channel="VH",swath="IW3",nominal_pulses=nrow,
         input_shape=[nrow,ncol],valid_range_columns=ncol-chirp_length+1,chirp_samples=chirp_length,
         sample_rate_hz=fs,pulse_interval_s=p["pri"],direct_correlation_error_over_peak=float(direct/peak),
         source="published measured echo exclusively",eligibility="next chronological complete IW3 from telemetry" if group==4 else "all subsequent IW3 groups in instrument order"))


if __name__=="__main__":
    main()

"""Independent checks of stored radio and image bytes, array operators and aggregate counts."""
from io import BytesIO
import json
import re
import zlib
import numpy as np
import tifffile
import zstandard
from metadata import HERE, PRIVATE, save
from admit import PRODUCT, WORK


def read(path):
    return json.loads(path.read_bytes())


def main():
    signed=read(HERE/"signals.json")
    plan=read(HERE/"coverage.json")
    assert len(plan["registered_geometry_only_plans"])==2
    assert len(set([plan["whole_registry"],plan["valid_focused_grid_centers"],plan["in_complete_window_and_water_comparison"]]))==1
    n=sum(g["actual_packet_range_windows"] for g in plan["registered_geometry_only_plans"] if g["within_budget"])
    assert signed["windows_with_actual_same_site_signals"]==n
    assert all(v["center"]["n"]==v["central_3x3_max"]["n"]==n for v in signed["local_contrast"].values())
    tree=WORK/PRODUCT
    nbytes=0;errors=[];ngr=0
    for branch in sorted(PRIVATE.glob("ordinary_*")):
        group=int(branch.name.split("_")[-1])
        chunks=sorted(branch.glob("ordinary_*_*.zst"),key=lambda p:int(p.stem.split("_")[-1]))
        if not chunks:
            continue
        ngr+=1
        nbytes+=sum(f.stat().st_size for f in chunks)
        shape=read(tree/f"shape{group}.json")["chunk_grid"]["configuration"]["chunk_shape"]
        pre=(tree/f"prefix{group}.bin").read_text(encoding="utf8")
        start=pre.index("{",pre.index("[",pre.index('"metadata"')))
        p=json.JSONDecoder().raw_decode(pre,start)[0]
        fq=4*37.53472224e6*{8:3/7,9:5/16,11:4/11}[p["range_decimation"]]
        nr=round(fq*p["tx_pulse_length"])
        t=np.arange(nr)/fq
        ref=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t**2))/np.sqrt(nr)
        contiguous=[]
        for f in chunks:
            idx=int(f.stem.split("_")[-1])
            if contiguous and idx!=contiguous[-1][0]+1:
                contiguous=[]
            a=np.frombuffer(zstandard.ZstdDecompressor().decompress(f.read_bytes(),max_output_size=np.prod(shape)*8),"<c8").reshape(shape)
            contiguous.append((idx,a[:64]))
            if len(contiguous)*shape[1] >= nr+16:
                break
        crop=np.concatenate([a for _,a in contiguous],axis=1)[:,:nr+15]
        assert crop.shape==(64,nr+15)
        direct=np.lib.stride_tricks.sliding_window_view(crop,nr,axis=1)@ref.conj()
        kernel=ref[::-1].conj()
        fft=np.fft.ifft(np.fft.fft(crop,crop.shape[1]+nr-1,axis=1)*np.fft.fft(kernel,crop.shape[1]+nr-1),axis=1)[:,nr-1:nr+15]
        assert np.max(abs(fft-direct))/np.max(abs(direct))<2e-6
        opened=direct*np.hanning(64)[:,None]
        manual=np.exp(-2j*np.pi*np.outer(np.arange(64),np.arange(64))/64)@opened/8
        expected=np.fft.fft(fft*np.hanning(64)[:,None],axis=0,norm="ortho")
        errors.append(float(np.max(abs(manual-expected))/np.max(abs(expected))))
    assert nbytes==signed["measured_baseline_echo_bytes"] and ngr==2 and max(errors)<2e-6
    tiles=0;values=0
    for folder in PRIVATE.glob("S1A_IW_GRDH*"):
        prefix=folder/"tiff_prefix.bin"
        if not prefix.is_file():
            continue
        with tifffile.TiffFile(BytesIO(prefix.read_bytes())) as tif:
            pg=tif.pages[2]
            assert int(pg.compression)==8 and pg.dtype.name=="uint16" and tif.byteorder=="<"
            for tile in folder.glob("tile_*.bin"):
                idx=int(re.fullmatch(r"tile_(\d+)",tile.stem).group(1))
                data=tile.read_bytes()
                assert len(data)==pg.databytecounts[idx]
                arr=np.frombuffer(zlib.decompress(data),"<u2").reshape(pg.tilelength,pg.tilewidth)
                if int(pg.predictor)==2:
                    arr=np.cumsum(arr,axis=1,dtype=np.uint16)
                else:
                    assert int(pg.predictor)==1
                assert np.array_equal(arr,pg.decode(data,idx)[0][0,:,:,0])
                tiles+=1;values+=arr.size
    assert tiles>0
    save("verification.json",dict(small_source_echo_bytes_independent_sum=nbytes,raw_groups_checked=ngr,
         independent_direct_chirp_and_hann_dft_relative_max=max(errors),independently_decoded_GRD_overview_tiles=tiles,
         zlib_pixels_equal_to_TIFF_reader=values,reference_coverage_and_arm_denominators_match=True,
         note="Direct range and Fourier algebra on independent arbitrary adjacent columns from the same little-endian complex blocks. GRD test compares every uint16 sample in the retrieved tiles, without target coordinates."))


if __name__=="__main__":
    main()

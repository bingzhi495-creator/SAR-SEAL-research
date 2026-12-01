"""Direct periodically interpolated Doppler checks on actual 128-bin measurements."""
import numpy as np
from spectra import LOCAL,DATA,HERE,old,read,save
from projector import C
import map as original


def independent(group,suffix):
    path=old.CACHE/str(group)
    p128=np.load(LOCAL/f"p128_{group}.npy",mmap_mode="r")
    clock=read(LOCAL/f"clock_{group}.json");t=np.array(clock["centres_s"])
    pri=clock["pri_s"];delay=clock["rank_swst_s"]
    freq=np.fft.fftshift(np.fft.fftfreq(128,d=pri));period=1/pri
    _,water,_=original.geometry(group)
    _,orbit=original.orbit()
    xml,=[x for x in original.annotations() if x.parent.name.endswith(suffix)]
    url=original.S3+original.S3ROOT+xml.parent.name+"/measurement/iw-vh.tiff"
    valid,xyz,_,_,_=original.subsample(xml,water,lambda r,c:original.intensity(url,r,c))
    params=original.prescription(read(path/"headers.json")["attributes"]["metadata"],xml)
    tx=orbit(t-delay);vtx=orbit(t-delay,1);rx=orbit(t);vrx=orbit(t,1)
    with np.load(LOCAL/f"water_{group}_{suffix}.npz") as z:prior=z["common128"][valid]
    selected=np.linspace(0,len(prior)-1,12,dtype=int)
    errors=[];wrapped=0
    for j in selected:
        levels=[]
        for point in xyz[:,j]:
            dr=tx-point
            rt=np.linalg.norm(dr,axis=1)
            rx_shifted=rx+((2*rt/C-delay)[:,None])*vrx
            ds=rx_shifted-point
            rr=np.linalg.norm(ds,axis=1)
            rates=np.sum(dr*vtx,axis=1)/rt+np.sum(ds*vrx,axis=1)/rr
            cols=((rr+rt)/C-params["physical_range_origin_s"])*params["fs"]
            dop=-params["carrier_hz"]*rates/C
            wrapped+=int(np.sum((dop<freq.min())|(dop>freq.max())))
            vals=[]
            for k,(c,f) in enumerate(zip(cols,dop)):
                lo=int(np.floor(c))
                v=[np.interp(f,freq,p128[k,:,col],period=period) for col in (lo,lo+1)]
                vals.append(np.interp(c,[lo,lo+1],v))
            levels.append(np.mean(vals))
        errors.append(abs(prior[j]-np.mean(levels))/prior[j])
    assert max(errors)<1.e-7
    return dict(scalar_cells=len(selected),scalar_subpoint_frame_interpolations=len(selected)*4*len(t),
                requested_frequencies_outside_center_bin_interval=wrapped,max_relative_difference=float(max(errors)))


if __name__=="__main__":
    save("verification.json",dict(independent_128_axis="fftshift(fftfreq) and periodic scalar interpolation",
         groups={"30":independent(30,"0C98"),"33":independent(33,"7FEE")}))

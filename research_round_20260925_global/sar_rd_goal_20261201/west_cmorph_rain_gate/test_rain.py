"""Check native-cell indexing, scaling, no-data, and half-hour boundaries."""
from datetime import datetime,timezone
from io import BytesIO

import h5py
import numpy as np

from rain import decode,asset


def test_half_hour():
    zero=datetime(2020,7,24,5,tzinfo=timezone.utc)
    epoch=int(zero.timestamp())
    lat=np.linspace(-60,60,1650)
    lon=np.linspace(0,360,4949)
    r,c=901,62
    with BytesIO() as raw:
        with h5py.File(raw,"w") as f:
            f["lat_bounds"]=np.column_stack((lat[:-1],lat[1:]))
            f["lon_bounds"]=np.column_stack((lon[:-1],lon[1:]))
            f["time"]=np.array([epoch,epoch+1800])
            f["time"].attrs["units"]=np.bytes_("seconds since 1970")
            f["time_bounds"]=np.array([[epoch,epoch+1799],[epoch+1800,epoch+3599]])
            v=f.create_dataset("cmorph",shape=(2,1649,4948),dtype="i2",chunks=(1,20,20),fillvalue=-999)
            v.attrs["units"]=np.bytes_("mm/hr")
            v.attrs["scale_factor"]=np.array([.01],dtype="f4")
            v.attrs["missing_value"]=-999
            v[0,r,c]=123
            v[1,r,c]=789
        data=raw.getvalue()
    pos=np.array([[np.mean(lat[r:r+2]),np.mean(lon[c:c+2])],
                  [np.mean(lat[r:r+2]),np.mean(lon[c+1:c+3])],[61,4]])
    a=datetime.fromtimestamp(epoch+1799,timezone.utc)
    b=datetime.fromtimestamp(epoch+1800,timezone.utc)
    early,period_a=decode(data,a,pos)
    late,period_b=decode(data,b,pos)
    np.testing.assert_allclose(early,[1.23,np.nan,np.nan])
    np.testing.assert_allclose(late,[7.89,np.nan,np.nan])
    assert period_a[1].endswith("05:29:59+00:00")
    assert period_b[0].endswith("05:30:00+00:00")
    assert asset(a)==asset(b) and asset(a).endswith("2020072405.nc")


if __name__=="__main__":
    test_half_hour()

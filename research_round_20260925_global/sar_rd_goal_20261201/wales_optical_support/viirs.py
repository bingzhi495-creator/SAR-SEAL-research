"""Check the two VIIRS DNB geolocation products active on the exact Wales date."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path[:0]=[str(PUBLIC/"non_sar_catalogue_coastal_screen"),str(PUBLIC/"wales_icoads_reference")]
from evaluate import same_collection
from screen import inspect

DATASETS=("VNP03DNB","VJ103DNB")


def main():
    item,region,t0,t1,_=same_collection()
    with ThreadPoolExecutor(4) as pool:
        cases={name:pool.submit(inspect,name,region,t0,t1) for name in DATASETS}
        controls={name:pool.submit(inspect,name) for name in DATASETS}
        result=dict(raw_id=item["id"],parent_geometry_sha256=sha256(region.wkb).hexdigest(),
                    start=t0.isoformat(),end=t1.isoformat(),reader_windows_s=180,
                    candidate={name:future.result() for name,future in cases.items()},
                    positive_controls={name:future.result() for name,future in controls.items()},
                    pixels_read=False,formal_scored=False)
    assert all(value["status"]==200 and value["returned_features"]==1
               for value in result["positive_controls"].values())
    (HERE/"viirs.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({k:(v["returned_features"],len(v["positive_intersections"]))
                      for k,v in result["candidate"].items()}))


if __name__=="__main__":
    main()

"""Verify a third provider's human event labels against a fixed small historical profile partition."""
from collections import Counter
from io import BytesIO
from pathlib import Path,PurePosixPath
import hashlib
import json
import re

import numpy as np
import pyarrow.parquet as pq

from archive import Archive,Public

HERE=Path(__file__).resolve().parent
RECORD="https://zenodo.org/api/records/18735421"
JOIN=["unit_id","acquisition_date","orbit_direction"]


def main():
    with Public() as s:
        r=s.get(RECORD,timeout=35);r.raise_for_status();meta=r.json()
        assert meta["metadata"]["license"]["id"]=="cc-by-4.0"
        files={f["key"]:f for f in meta["files"]}
        manual=files["swath_profile_time_series_validation.parquet"]
        response=s.get(manual["links"]["self"],timeout=(10,45));response.raise_for_status()
        raw=response.content
        assert manual["checksum"]=="md5:"+hashlib.md5(raw).hexdigest()
        gold=pq.ParquetFile(BytesIO(raw)).read(columns=JOIN+["label"]).to_pandas()
        spec=files["swath_profile_time_series.zip"]
        a=Archive(s,spec["links"]["self"],spec["size"])
        choices=sorted((m.compress_size,k) for k,m in a.members.items()
            if re.fullmatch(r"part_\d+_swath_profile_time_series\.parquet",PurePosixPath(k).name))
        if not choices:
            # Some releases put the partition index after the dataset name.
            choices=sorted((m.compress_size,k) for k,m in a.members.items()
                if PurePosixPath(k).name.startswith("part_") and k.endswith("_swath_profile_time_series.parquet"))
        assert len(choices)==128
        _,first=choices[0]
        buf=a.member(first,32*1024**2)
        pf=pq.ParquetFile(BytesIO(buf))
        profile="swath_profile_horizontal_max"
        observations=pf.read(columns=JOIN+[profile,"baseline_label"]).to_pandas()
        duplicates_gold=gold.duplicated(JOIN,keep=False)
        duplicates_obs=observations.duplicated(JOIN,keep=False)
        match=observations.loc[~duplicates_obs].merge(gold.loc[~duplicates_gold],on=JOIN,validate="one_to_one")
        sizes=Counter(); variable=0; finite=0; same=0
        for v in match[profile]:
            x=np.asarray(v,dtype=float)
            sizes[len(x)]+=1
            finite+=int(x.ndim==1 and len(x)>0 and np.isfinite(x).all())
            variable+=int(x.ndim==1 and len(x)>0 and np.isfinite(x).all() and np.ptp(x)>0)
        same=int((match["baseline_label"]==match["label"]).sum())
        summary=dict(doi="10.5281/zenodo.18735421",rights="CC BY 4.0",manual_reference_rows=len(gold),
            manual_distinct_registered_units=int(gold["unit_id"].nunique()),
            manual_class_rows=Counter(gold["label"]),number_of_profile_partitions=len(choices),
            selection="smallest compressed measurement partition; no class, position or score used",
            measured_partition_rows=len(observations),measured_partition_compressed_bytes=choices[0][0],
            ambiguous_key_rows_within_gold=int(duplicates_gold.sum()),ambiguous_key_rows_within_partition=int(duplicates_obs.sum()),
            matched_unique_events=len(match),matched_manual_classes=Counter(match["label"]),
            matched_distinct_registered_units=int(match["unit_id"].nunique()),
            paired_profiles_finite=finite,paired_profiles_nonconstant=variable,size_histogram=sizes,
            baseline_class_agrees_with_manual_on_matched_rows=same,join_fields=JOIN,
            per_location_results_exported=False,read_spatial_layers_for_pairing=False)
    (HERE/"profiles.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()

"""Read only array dimensions and the first public radar packet header in each burst."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from urllib.parse import urlencode

from shapely.ops import unary_union

from fetch_public import BUCKET, CACHE, HERE, ZARR, metadata, request
from inventory import catalog, projected, regional_rings, store, water_masks

FIRST = datetime(1980, 1, 6, tzinfo=timezone.utc)
ROOT_META = BUCKET + ZARR + "/"
TREE = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/" + ZARR


def read_header(idx):
    name = CACHE / f"first_instrument_{idx}.json"
    if name.exists():
        return json.loads(name.read_text())
    base = ROOT_META + f"burst_{idx}/"
    dims = metadata(f"echo{idx}_dims.json", base + "echo/zarr.json")
    with request(base + "zarr.json?inventory_first_packet=1", 0, 7999) as reply:
        body = reply.read(8000).decode("utf-8")
    start = body.index("{", body.index("[", body.index('"metadata"')))
    first, _ = json.JSONDecoder().raw_decode(body, start)
    assert first["signal_type"] == 0 and first["sync_marker_valid"]
    assert first["samples_per_line"] == dims["shape"][1] and dims["data_type"] == "complex64"
    stamp = FIRST + timedelta(seconds=first["coarse_time"] + first["fine_time"] - 18)
    estimated_last = stamp + timedelta(seconds=(dims["shape"][0] - 1) * first["pri"])
    record = dict(index=idx, swath="IW" + str(first["swath_number"] - 9),
                  first_utc=stamp.isoformat(timespec="microseconds"), pri_s=first["pri"],
                  echo_shape=dims["shape"], declared_type=dims["data_type"],
                  nominal_last_utc=estimated_last.isoformat(timespec="microseconds"))
    store(name, record)
    return record


def main():
    root = metadata("root.json", ROOT_META + "zarr.json")["attributes"]
    items = metadata("tree_bursts.json", TREE + "?recursive=false&limit=100")
    ids = sorted(int(r["path"].split("/burst_")[-1]) for r in items if r["type"] == "directory" and "/burst_" in r["path"])
    assert ids == list(range(len(ids)))
    with ThreadPoolExecutor(8) as pool:
        headers = list(pool.map(read_header, ids))
    assert all(a["first_utc"] < b["first_utc"] for a,b in zip(headers,headers[1:]))
    store(CACHE / "pulse_headers.json", headers)
    cmr = metadata("slc_bursts.json", "https://cmr.earthdata.nasa.gov/search/granules.json?" + urlencode({
        "collection_concept_id": "C2709161906-ASF", "temporal": "2024-10-26T05:08:32Z,2024-10-26T05:09:16Z",
        "page_size": 200}))
    rows = []
    for r in cmr["feed"]["entry"]:
        if "_VV_" not in r["title"] or not any("_056269_06E3F0_" in p["href"] for p in r["links"]):
            continue
        pairs = []
        for ring in r["polygons"]:
            for txt in ring:
                numbers = list(map(float,txt.split()))
                pairs.append(list(zip(numbers[1::2],numbers[::2])))
        rows.append((r["title"],r["title"].split("_")[2],
                     datetime.fromisoformat(r["time_start"].replace("Z","+00:00")),
                     datetime.fromisoformat(r["time_end"].replace("Z","+00:00")),regional_rings(pairs)))
    dk, sea = water_masks()
    denmark = sea.intersection(dk)
    raw_polygon, = [r[2] for r in catalog() if r[0] == ZARR]
    joined = []
    for h in headers:
        first = datetime.fromisoformat(h["first_utc"])
        last = datetime.fromisoformat(h["nominal_last_utc"])
        mid = first + (last - first) / 2
        cand = [r for r in rows if r[1] == h["swath"] and r[2] <= mid <= r[3]]
        # CMR sensing start/end can cover multiple overlapping TOPS apertures.
        # Find the centered aperture; record all multiplicities for transparency.
        assert cand, (h["index"],h["swath"],first,mid)
        selected = min(cand,key=lambda r:abs((r[2] + (r[3]-r[2])/2 - mid).total_seconds()))
        joined.append((h,selected,len(cand)))
    assert len(set(r[0] for _,r,_ in joined)) == len(joined)
    by = {}
    for swath in ("IW1","IW2","IW3"):
        subset = [(h,r) for h,r,_ in joined if h["swath"]==swath]
        polys = [r[-1] for h,r in subset]
        union = unary_union(polys)
        by[swath] = dict(bursts=len(subset), echo_shape_counts=dict(Counter(
                   f"{h['echo_shape'][0]}x{h['echo_shape'][1]}" for h,r in subset)),
                   with_catalog_sea=sum(p.intersection(sea).area>0 for p in polys),
                   with_catalog_danish_sea=sum(p.intersection(denmark).area>0 for p in polys),
                   indices_with_catalog_danish_sea=[h["index"] for h,r in subset if
                                                    r[-1].intersection(denmark).area>0],
                   catalog_sea_union_km2=round(projected(union.intersection(sea)).area/1e6,2),
                   catalog_danish_sea_union_km2=round(projected(union.intersection(denmark)).area/1e6,2),
                   also_in_raw_polygon_sea_km2=round(projected(union.intersection(raw_polygon).intersection(sea)).area/1e6,2),
                   also_in_raw_polygon_danish_sea_km2=round(projected(union.intersection(raw_polygon).intersection(denmark)).area/1e6,2))
    store(HERE / "instrument.json", dict(product=root["l0_name"], polarization="VV",declared_type="complex64",
          total_bursts=len(headers),total_samples=sum(h["echo_shape"][0]*h["echo_shape"][1] for h in headers),
          ephemeris_rows=len(root["ephemeris"]), focused_catalog="NASA ASF Sentinel-1 burst SLC",
          midtime_catalog_matches_per_raw_burst=dict(Counter(n for _,_,n in joined)), per_swath=by,
          exact_first_pulse_and_declared_dimensions_read=True, actual_last_pulse_read=False,
          signal_samples_read=False, burst_to_vessel_links_computed=False,
          scope="Nominal focused burst sea coverage; actual usable projected RD interiors require independent processing."))


if __name__ == "__main__":
    main()

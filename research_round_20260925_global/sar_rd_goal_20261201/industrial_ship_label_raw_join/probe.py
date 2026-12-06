"""Join manually labeled public Sentinel-1 vessel tiles to released RAW parent metadata."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import md5, sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import numcodecs
from pyproj import Geod
import shapely
from shapely.geometry import Point, Polygon, shape
from shapely.ops import nearest_points

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"external_nonship_sources"))
from archive import Archive, Public

PUBLIC = "https://ndownloader.figshare.com/files"
TRAINING = "https://api.figshare.com/v2/articles/24309469/versions/3"
EVALUATION = "https://api.figshare.com/v2/articles/24309475"
PRODUCT = re.compile(r"^(S1[ABCD])_IW_(?:GRD[HM]|RAW_)_(?:1S[A-Z]{2}|0S[A-Z]{2})_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_[0-9A-F]{4}(?:\.SAFE)?$")
GEOD = Geod(ellps="WGS84")
PREFIX = "detection_tiles_v4.zarr"


def read_public(session, url, cap, verify_size=None, verify_md5=None):
    with session.get(url, timeout=(10,30), stream=True, headers={"Accept-Encoding":"identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(cap+1, decode_content=True)
        if not 0 < len(data) <= cap:
            raise ValueError("Public response exceeds experiment scope")
        if verify_size is not None and len(data)!=verify_size:
            raise ValueError("Unexpected published archive size")
        if verify_md5 is not None and md5(data).hexdigest()!=verify_md5:
            raise ValueError("Published archive MD5 differs")
        return data, dict(url=url, bytes=len(data), http=response.status_code, sha256=sha256(data).hexdigest())


def load_index(folder):
    raw = {key: Polygon(max(v["points"], key=len)) for p in sorted(folder.glob("cmr[0-9]*.json"))
           for key,v in json.loads(p.read_bytes()).items()}
    records = json.loads((folder/"cdse_20250331T094256.json").read_bytes())["value"]
    extra, = [x for x in records if x["Name"].endswith("_C426.SAFE")]
    raw[extra["Name"]] = shape(extra["GeoFootprint"])
    if len(raw)!=145 or any(not g.is_valid for g in raw.values()):
        raise ValueError("Expected the 145 prior ordinary catalogue footprints")
    return raw


def parts(name):
    found = PRODUCT.fullmatch(name)
    if found is None:
        raise ValueError(f"Unknown public acquisition name {name!r}")
    sat, start, stop, orbit, take = found.groups()
    return (sat, orbit, take), (start, stop)


def timestamp(text):
    return datetime.strptime(text,"%Y%m%dT%H%M%S")


def label_parts(identifier):
    scene, x, y = identifier.split(";")
    lon, lat = float(x), float(y)
    if not -180<=lon<=180 or not -90<=lat<=90:
        raise ValueError("Out-of-bounds coordinate")
    return scene, lon, lat


def annotate(samples, raw):
    grouped = defaultdict(list)
    for identifier, classification in samples:
        name, lon, lat = label_parts(identifier)
        grouped[name].append((Point(lon,lat), classification))
    compare = defaultdict(list)
    for name, geometry in raw.items():
        key, times = parts(name)
        compare[key].append((name, times, geometry))
    detail, coverage = [], Counter()
    strict, nearby = Counter(), Counter()
    label_counts = Counter()
    for name, points in sorted(grouped.items()):
        key, interval = parts(name)
        for _,label in points:
            label_counts[f"presence_{int(label)}"]+=1
        for raw_name, bounds, area in compare[key]:
            gap = max(0, (timestamp(bounds[0])-timestamp(interval[1])).total_seconds(),
                      (timestamp(interval[0])-timestamp(bounds[1])).total_seconds())
            inside, labels, distances = Counter(), Counter(), []
            for point,label in points:
                known = f"presence_{int(label)}"
                labels[known]+=1
                if area.covers(point):
                    inside[known]+=1
                else:
                    nearest = nearest_points(area,point)[0]
                    distances.append(GEOD.inv(nearest.x, nearest.y,point.x,point.y)[2])
            detail.append(dict(raw_parent=raw_name, focused_scene=name,time_gap_between_intervals_s=gap,
                   labels=dict(labels), locations_within_nominal_raw=dict(inside),
                   outside_point_min_distance_km=round(min(distances)/1000,3) if distances else None))
            coverage["same_datatake_pairs"]+=len(points)
            coverage["same_datatake_scene_pairs"]+=1
            coverage["same_datatake_time_overlapping_pairs"]+=len(points) if gap==0 else 0
            coverage["same_datatake_180s_pairs"]+=len(points) if gap<=180 else 0
            if gap==0:
                strict.update(inside)
            if gap<=180:
                nearby.update(inside)
    return dict(sample_rows=len(samples), focused_scenes=len(grouped), labels=dict(label_counts),
                utc_dates_with_any_raw=len({parts(name)[1][0][:8] for name in raw} &
                                           {parts(name)[1][0][:8] for name in grouped}),
                same_datatake_pairs=coverage["same_datatake_pairs"],
                same_datatake_scene_pairs=coverage["same_datatake_scene_pairs"],
                same_datatake_time_overlapping_pairs=coverage["same_datatake_time_overlapping_pairs"],
                same_datatake_180s_pairs=coverage["same_datatake_180s_pairs"],
                strict_same_time_and_space=dict(strict), near_180s_same_datatake_and_space=dict(nearby),
                only_aggregate_pair_diagnostics=detail)


def zvector(store, prefix):
    parts = store.directory(prefix)
    desc = json.loads(parts.pop(".zarray"))
    codec = numcodecs.get_codec(desc["compressor"])
    string = numcodecs.get_codec(desc["filters"][0]) if desc["filters"] else None
    assert all(k.isdigit() or k == ".zattrs" for k in parts)
    keys = sorted((int(k),k) for k in parts if k.isdigit())
    assert [i for i,_ in keys] == list(range(len(keys)))
    vectors = []
    for _,key in keys:
        data = codec.decode(parts[key])
        vectors.append(string.decode(data) if string else np.frombuffer(data, dtype=desc["dtype"]))
    result = np.concatenate(vectors)[:desc["shape"][0]]
    if len(result)!=desc["shape"][0]:
        raise ValueError("Incomplete author vector")
    return result


def train_and_eval():
    with Public() as session:
        raw, source = read_public(session, TRAINING, 50_000)
        training = json.loads(raw)
        f, = [x for x in training["files"] if x["name"]=="detection_tiles.zip"]
        arc = Archive(session, f["download_url"], f["size"])
        paths = [PREFIX+"/"+n for n in ("detect_id","detect_lat","detect_lon","presence")]
        paths += [PREFIX+".index/"+tag for tag in ("test/base","test/null","train/all/train")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids, lat, lon, label, test, test_null, train = list(pool.map(lambda path:zvector(arc,path),paths))
        assert len(ids)==len(lat)==len(lon)==len(label)==11965
        assert len(np.unique(test))==3172 and len(np.unique(test_null))==3196 and len(np.unique(train))==8673
        assert np.intersect1d(test,train).size==0
        parsed = np.array([(label_parts(i)[1:]) for i in ids])
        err = np.abs(parsed-np.column_stack((lon,lat)))
        assert err.max()<=2e-5
        rows = [(str(k),bool(p)) for k,p in zip(ids,label,strict=True)]
        assert set(label.tolist())<= {0,1}
        return rows, test, test_null, train, dict(source=source,size=f["size"],members_inspected=paths,
                   author_path=f["download_url"], bounded_zip_range_bytes=arc.bytes,
                   maximum_identifier_numeric_coordinates_delta_deg=round(float(err.max()),8),
                   source_license=training["license"]["name"])


def test_csv():
    with Public() as session:
        data, receipt = read_public(session,EVALUATION,150_000)
        index = json.loads(data)
        test, = [v for v in index["files"] if v["name"]=="vessels_test.csv.zip"]
        raw, transmitted = read_public(session, test["download_url"], 100_000,
                      verify_size=test["size"],verify_md5=test["computed_md5"])
        z = ZipFile(BytesIO(raw))
        assert z.namelist()==["vessels_test.csv"]
        return [(x["detect_id"],bool(int(x["presence"]))) for x in csv.DictReader(
                    TextIOWrapper(z.open("vessels_test.csv"),encoding="utf8"))], dict(source=receipt,
                         fully_verified_ZIP=transmitted, md5=test["computed_md5"], member_crc32=f"{z.infolist()[0].CRC:08x}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ordinary_catalogue",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    raw = load_index(args.ordinary_catalogue)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tables = pool.submit(train_and_eval)
        published, metrics = test_csv()
        print("Author heldout",len(published),len(raw),flush=True)
        rows, test, test_null, train, source = tables.result()
    agree = Counter(published)==Counter(rows[i] for i in test)
    if not agree:
        raise ValueError("The author test CSV is not an exact copy of the Zarr base test split")
    reports = dict(
          author_test_csv=annotate(published,raw),
          author_base_test_zarr=annotate([rows[i] for i in test],raw),
          author_null_test_zarr=annotate([rows[i] for i in test_null],raw),
          author_train_zarr=annotate([rows[i] for i in train],raw),
          all_public_zarr_rows=annotate(rows,raw))
    assert reports["author_test_csv"]==reports["author_base_test_zarr"]
    result = dict(catalogue_size=len(raw), csv_mirrors_author_base_test_exact=True, source_csv=metrics,
                  source_zarr=source, cohorts=reports, retained_precise_labels=False,
                  scientific_echo_read=False, formal_metrics=None)
    with args.output.open("x",encoding="utf8") as output:
        json.dump(result,output,indent=2,sort_keys=True,allow_nan=False)
        output.write("\n")
    print({k:{x:y[x] for x in ("sample_rows","same_datatake_pairs","same_datatake_time_overlapping_pairs",
          "strict_same_time_and_space","near_180s_same_datatake_and_space")} for k,y in reports.items()},flush=True)


if __name__=="__main__":
    main()

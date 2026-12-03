"""Read only GFW calendar-day tiles and official ASF scene polygons for 26 October 2024."""
from argparse import ArgumentParser
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from shutil import which
import subprocess
import tarfile

import requests
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union


UTC_DAY = datetime(2024, 10, 26, tzinfo=timezone.utc)
DAY = int(UTC_DAY.timestamp() * 1000)
ONE_DAY_MS = 86_400_000
RAW = Polygon([(19.2686, 55.1351), (15.4057, 55.4476), (14.9008, 53.5004), (18.5854, 53.1966)])
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
BASE = ("https://tiledimageservices7.arcgis.com/rUSNqhFNeFnLs98e/arcgis/rest/services/"
        "sar_detection_daily_{}_v02/ImageServer")
SCENE = "S1A_IW_GRDH_1SDV_20241026T050841_20241026T050906_056269_06E3F0_103D"
DECODER_URL = "https://registry.npmjs.org/lerc/-/lerc-4.1.2.tgz"
DECODER_SHA256 = "66eeb2d8fc179b7739c926b36d76938a7af715952fd2f753e4171761e8bf2028"
NODE_DECODER = """
const fs = require('node:fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
(async () => {
  const nodeProcess = globalThis.process;
  globalThis.process = undefined;
  globalThis.window = {};
  globalThis.location = {href: 'https://registry.npmjs.org/lerc/4.1.2'};
  let module;
  try {
    module = await import('data:text/javascript;base64,' + input.module);
    await module.load({locateFile: () => 'data:application/wasm;base64,' + input.wasm});
  } finally {
    globalThis.process = nodeProcess;
  }
  const output = input.tiles.map(encoded => {
    const data = Buffer.from(encoded, 'base64');
    const layout = module.getBlobInfo(data);
    const tile = module.decode(data);
    if (tile.pixelType !== 'U8' || tile.width !== 256 || tile.height !== 256 ||
        layout.blobSize !== data.length || tile.pixels.length !== 1) {
      throw new Error('Invalid provider tile dimensions or encoding');
    }
    const pixels = tile.pixels[0];
    const positives = [];
    let n = 0;
    for (let i = 0; i < pixels.length; i++) {
      if (tile.mask && !tile.mask[i]) continue;
      n++;
      if (pixels[i] > 0) positives.push([i, pixels[i]]);
    }
    if (n !== tile.validPixelCount) throw new Error('Tile mask and header disagree');
    return positives;
  });
  process.stdout.write(JSON.stringify(output));
})().catch(error => { process.stderr.write(String(error)); process.exitCode = 1; });
"""


def fetch(url, params, byte_limit, trust_env=False):
    with requests.Session() as session:
        session.trust_env = trust_env
        with session.get(url, params=params, timeout=(6, 12), stream=True,
                         headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            raw = response.raw.read(byte_limit + 1, decode_content=True)
    if len(raw) > byte_limit:
        raise ValueError("Scoped public response exceeded its byte ceiling")
    return raw, dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def decode(decoder, tiles):
    def encoded(blob):
        return b64encode(blob).decode("ascii")

    with tarfile.open(fileobj=BytesIO(decoder), mode="r:gz") as archive:
        module = archive.extractfile("package/LercDecode.es.js").read()
        wasm = archive.extractfile("package/lerc-wasm.wasm").read()
    input_data = json.dumps(dict(module=encoded(module), wasm=encoded(wasm), tiles=[encoded(t) for t in tiles]))
    node = which("node")
    if node is None:
        raise ValueError("Node.js is required to run the vendor LERC decoder")
    environment = {key: os.environ[key] for key in ("SystemRoot",) if key in os.environ}
    result = subprocess.run([node, "-e", NODE_DECODER], input=input_data, text=True, env=environment,
                            capture_output=True, timeout=10)
    if result.returncode:
        raise ValueError("Vendor LERC decoder failed: " + result.stderr[:300])
    return json.loads(result.stdout)


def get_layer(kind):
    url = BASE.format(kind)
    meta, m = fetch(url, {"f": "json"}, 20_000)
    document = json.loads(meta)
    tile = document["tileInfo"]
    if (tile["format"], tile["origin"], tile["rows"], tile["cols"], tile["lods"][-1]["resolution"],
            tile["spatialReference"]["wkid"]) != ("LERC2D", {"x": -180, "y": 90}, 256, 256, .01, 4326):
        raise ValueError("Provider tile scheme disagrees with the locked data grid")
    slices, s = fetch(url + "/slices", {"f": "json"}, 360_000)
    rows = json.loads(slices)["slices"]
    selected = {}
    for day in (DAY - ONE_DAY_MS, DAY, DAY + ONE_DAY_MS):
        candidates = [row["sliceId"] for row in rows if row["multidimensionalDefinition"][0]["values"] == [day]]
        if len(candidates) != 1:
            raise ValueError("Provider lacks a unique calendar-day UTC slice for target or control")
        selected[day] = candidates[0]
    return kind, url, selected, m, s


def get_asf():
    q = dict(platform="Sentinel-1A", processingLevel="GRD_HD", intersectsWith=RAW.wkt,
             start="2024-10-26T00:00:00Z", end="2024-10-26T23:59:59Z", output="geojson", maxResults=50)
    payload, meta = fetch(ASF, q, 60_000)
    features = json.loads(payload)["features"]
    if not features or len(features) >= q["maxResults"]:
        raise ValueError("Truncated catalog query")
    records = {item["properties"]["sceneName"]: (shape(item["geometry"]), item["properties"]["startTime"])
               for item in features}
    if SCENE not in records:
        raise ValueError("Cannot identify the exact GRD counterpart to the public RAW")
    overlap_scene = RAW.intersection(records[SCENE][0])
    other_pass = unary_union([footprint for key, (footprint, _) in records.items() if "056269_06E3F0_" not in key])
    other_slices = unary_union([footprint for key, (footprint, _) in records.items() if key != SCENE and "056269_06E3F0_" in key])
    return meta, records, overlap_scene, other_pass, other_slices


def get_tile(url, slice_id, row, col):
    return fetch(url + f"/tile/7/{row}/{col}", {"sliceId": slice_id}, 4_096)


def summarize(tiles, all_positive, target, other_pass, other_slices):
    eligible = dict(positive_nominal_overlap=0, positive_nominal_whole_cell=0,
                    positive_nominal_cells_touching_in_day_other_pass=0, positive_whole_cells_exclusive_to_this_overpass=0,
                    positive_whole_cells_exclusive_to_exact_grd_product=0, sum_positive_cell_values_in_nominal_overlap=0)
    for (row, col, _, _), positives in zip(tiles, all_positive):
        for index, value in positives:
            j, i = divmod(index, 256)
            west, north = -180 + (256*col + i)*.01, 90 - (256*row + j)*.01
            cell = box(west, north-.01, west+.01, north)
            if not target.intersects(cell):
                continue
            eligible["positive_nominal_overlap"] += 1
            eligible["sum_positive_cell_values_in_nominal_overlap"] += value
            time_ambiguous = other_pass.intersects(cell)
            eligible["positive_nominal_cells_touching_in_day_other_pass"] += int(time_ambiguous)
            if target.covers(cell):
                eligible["positive_nominal_whole_cell"] += 1
                eligible["positive_whole_cells_exclusive_to_this_overpass"] += int(not time_ambiguous)
                eligible["positive_whole_cells_exclusive_to_exact_grd_product"] += int(not time_ambiguous and not other_slices.intersects(cell))
    return eligible


def read():
    with ThreadPoolExecutor(8) as pool:
        decoder = pool.submit(fetch, DECODER_URL, None, 65_000, True)
        group = [pool.submit(get_layer, key) for key in ("matched", "unmatched")]
        asf = pool.submit(get_asf)
        layers = [item.result() for item in group]
        a, records, target, other, adjacent = asf.result()
        jobs = [(kind, row, col, pool.submit(get_tile, url, ids[DAY], row, col)) for kind, url, ids, m, s in layers
                for row in (13, 14) for col in (76, 77)]
        control_jobs = {(kind, day): pool.submit(get_tile, url, ids[day], 13, 76)
                        for kind, url, ids, m, s in layers for day in (DAY - ONE_DAY_MS, DAY + ONE_DAY_MS)}
        responses = {key: [] for key, *_ in layers}
        for kind, row, col, pending in jobs:
            original, evidence = pending.result()
            responses[kind].append((row, col, original, evidence))
        package, decoder_evidence = decoder.result()
        controls = {key: pending.result() for key, pending in control_jobs.items()}
    if decoder_evidence["sha256"] != DECODER_SHA256:
        raise ValueError("The LERC package differs from the verified distributor release")
    decoded = decode(package, [raw for tiles in responses.values() for _, _, raw, _ in tiles])
    positive_results = dict(zip(responses, (decoded[:4], decoded[4:])))
    control_positive = decode(package, [raw for raw, _ in controls.values()])
    control_results = {}
    for ((category, day), (_, tile_receipt)), positives in zip(controls.items(), control_positive):
        day_key = datetime.fromtimestamp(day / 1000, timezone.utc).date().isoformat()
        control_results.setdefault(day_key, {})[category] = dict(**tile_receipt, row=13, col=76,
                                                                tile_positive_cells=len(positives))
    for result in control_results.values():
        result["matched_unmatched_bytes_equal"] = result["matched"]["sha256"] == result["unmatched"]["sha256"]
    return dict(utc_day=UTC_DAY.date().isoformat(), raster_angular_cell_spacing=0.01,
                independent_site_or_ship_identity=False, official_catalog_url=ASF, asf_response=a,
                decoder=dict(source=DECODER_URL, **decoder_evidence),
                adjacent_day_controls=control_results,
                target_all_tile_category_bytes_equal=all(m[2] == u[2] for m, u in zip(responses["matched"], responses["unmatched"])),
                exact_grd=SCENE, asf_day_matched_scenes={name: start for name, (_, start) in records.items()},
                raster_layers={key: dict(layer=url, slice_id=ids[DAY], layer_metadata=meta, slice_metadata=slices,
                                         control_slices={datetime.fromtimestamp(day/1000, timezone.utc).date().isoformat(): sid
                                                         for day,sid in ids.items() if day != DAY},
                                         actual_tiles=[dict(row=row, col=col, **evidence) for row,col,_,evidence in responses[key]],
                                         **summarize(responses[key], positive_results[key], target, other, adjacent))
                               for key, url, ids, meta, slices in layers}, no_ais=True, no_radar_signal=True,
                all_counts_are_calendar_day_raster_cells=True, aggregate_raster_retained=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = read()
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out))

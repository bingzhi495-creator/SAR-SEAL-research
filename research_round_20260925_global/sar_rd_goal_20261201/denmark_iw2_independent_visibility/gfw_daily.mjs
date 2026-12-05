import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

const [, , gridFile, receiptFile, lercPath] = process.argv;
const lerc = lercPath ? (await import(pathToFileURL(lercPath))).default : (await import("lerc")).default;
const server = "https://tiledimageservices.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/sar_detection_daily_unmatched_v1/ImageServer";
const day = "2024-04-03T00:00:00.000Z";
const variable = "SAR Detection - Unmatched";
const cap = 500_000;
const grid = JSON.parse(await readFile(gridFile, "utf8"));
if (grid.epsg !== 6933 || grid.cell_size_m !== 500 || grid.centers_6933.length !== 18) {
  throw new Error("Expected registered common equal-area support");
}

const a = 6378137;
const e2 = 0.0066943799901413165;
const e = Math.sqrt(e2);
const k0 = Math.cos(Math.PI / 6) / Math.sqrt(1 - e2 / 4);
const deg = 180 / Math.PI;
function projectLatitude(latitude) {
  const s = Math.sin(latitude);
  const q = (1 - e2) * (s / (1 - e2 * s * s) - Math.log((1 - e * s) / (1 + e * s)) / (2 * e));
  return a * q / (2 * k0);
}
function inverseLatitude(y) {
  let min = -Math.PI / 2;
  let max = Math.PI / 2;
  for (let i = 0; i < 45; i += 1) {
    const mid = (min + max) / 2;
    if (projectLatitude(mid) < y) min = mid;
    else max = mid;
  }
  return (min + max) * deg / 2;
}
const half = grid.cell_size_m / 2;
const extent = grid.centers_6933.map(([x, y]) => [
  (x - half) * deg / (a * k0), inverseLatitude(y - half),
  (x + half) * deg / (a * k0), inverseLatitude(y + half),
]);
function overlaps(a, b) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

async function limitedFetch(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(15_000) });
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > cap) {
      await reader.cancel();
      throw new Error("Public endpoint exceeded fixed response limit");
    }
    chunks.push(value);
  }
  const bytes = Buffer.concat(chunks);
  return { status: response.status, blank: response.headers.get("blank-tile"),
    bytes, sha256: createHash("sha256").update(bytes).digest("hex") };
}
function parse({bytes, status}) {
  if (status !== 200) throw new Error("Public metadata response failed");
  return JSON.parse(bytes.toString("utf8"));
}

const metadata = parse(await limitedFetch(server + "?f=json"));
const tiles = metadata.tileInfo;
if (tiles.spatialReference.wkid !== 4326 || tiles.rows !== 256 || tiles.cols !== 256) {
  throw new Error("Unexpected public tile grid");
}
const {resolution: scale, level} = tiles.lods.at(-1);
const origin = tiles.origin;
const dims = [{"variableName": variable, "dimensionName": "StdTime", "values": [Date.parse(day)], "isSlice": true}];
const spec = new URLSearchParams({f: "json", multidimensionalDefinition: JSON.stringify(dims)});
const {slices} = parse(await limitedFetch(server + "/slices?" + spec));
if (slices.length !== 1 || slices[0].multidimensionalDefinition[0].values[0] !== Date.parse(day)) {
  throw new Error("Requested daily slice failed date check");
}
const {sliceId} = slices[0];
const tileIndex = new Map();
for (const [w, s, e, n] of extent) {
  for (let row = Math.floor((origin.y - n) / (scale * 256)); row <= Math.floor((origin.y - s) / (scale * 256)); row += 1) {
    for (let col = Math.floor((w - origin.x) / (scale * 256)); col <= Math.floor((e - origin.x) / (scale * 256)); col += 1) {
      tileIndex.set(row + "," + col, [row, col]);
    }
  }
}
if (tileIndex.size > 4) throw new Error("Unexpected daily tile count");
await lerc.load();
const evidence = [];
for (const [tileRow, tileCol] of tileIndex.values()) {
  const tile = server + "/tile/" + level + "/" + tileRow + "/" + tileCol + "?sliceId=" + sliceId;
  const { status, blank, bytes, sha256 } = await limitedFetch(tile);
  const strict = await limitedFetch(tile + "&blankTile=false");
  const row = {status, blank, bytes: bytes.length, sha256, noBlankFallbackStatus: strict.status};
  if (status === 200 && blank !== "true") {
    const { width, height, pixels, mask } = lerc.decode(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    if (width !== 256 || height !== 256 || pixels.length !== 1) throw new Error("Unexpected LERC output");
    let inScope = 0;
    let valid = 0;
    let nonzero = 0;
    let positiveElsewhereInTile = false;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const id = y * width + x;
        const west = origin.x + (tileCol * width + x) * scale;
        const north = origin.y - (tileRow * height + y) * scale;
        if (!extent.some(area => overlaps(area, [west, north - scale, west + scale, north]))) {
          if ((!mask || mask[id]) && pixels[0][id] > 0) positiveElsewhereInTile = true;
          continue;
        }
        inScope += 1;
        if (mask && !mask[id]) continue;
        valid += 1;
        nonzero += pixels[0][id] > 0 ? 1 : 0;
      }
    }
    Object.assign(row, { overlappingGridPixels: inScope, validOverlappingGridPixels: valid,
      nonzeroOverlappingGridPixels: nonzero, positiveElsewhereInTile });
  }
  evidence.push(row);
}
const control = await limitedFetch(server + "/tile/0/0/0?sliceId=" + sliceId + "&blankTile=false");
const coarseSameDayControl = {status: control.status, blank: control.blank, bytes: control.bytes.length};
if (control.status === 200 && control.blank !== "true") {
  const decoded = lerc.decode(control.bytes.buffer.slice(control.bytes.byteOffset, control.bytes.byteOffset + control.bytes.byteLength));
  coarseSameDayControl.hasPositivePixel = decoded.pixels[0].some((v, i) => v > 0 && (!decoded.mask || decoded.mask[i]));
}
const receipt = {coarseSameDayControl, dayUTC: day.slice(0, 10), sliceId, resolutionDegrees: scale, level,
  tilesChecked: evidence.length, evidence, maskNorthOfEmitDocumentedRange: extent.every(area => area[1] > 54),
  rasterOrCoordinatesSaved: false};
await writeFile(receiptFile, JSON.stringify(receipt, null, 2) + "\n");

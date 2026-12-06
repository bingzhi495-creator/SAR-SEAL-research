"use strict";
const byId = (id) => document.getElementById(id);
const sourceNames = Object.keys(CORPUS.sources);
const visibilityChoices = ["clear", "partial", "poor"];
const markedKinds = ["vessel_like", "unclassified", "likely_infrastructure_or_artifact"];
const masks = new Map();
const required = sourceNames.flatMap((source) => Object.entries(CORPUS.sources[source])
  .filter(([, tile]) => tile.valid_pixels > 0).map(([id]) => source + "/" + id));
const allTiles = new Set(sourceNames.flatMap((source) => Object.keys(CORPUS.sources[source])
  .map((id) => source + "/" + id)));
const origins = [[8, 24], [328, 24], [8, 363], [328, 363]];
let state;

function report(message) {
  byId("message").textContent = message;
}

function validLocation(key, x, y) {
  if (!allTiles.has(key) || !Number.isInteger(x) || !Number.isInteger(y)
      || x < 0 || y < 0 || x >= CORPUS.width || y >= CORPUS.height) return false;
  if (!masks.has(key)) {
    const [source, tile] = key.split("/");
    masks.set(key, atob(CORPUS.sources[source][tile].mask));
  }
  const index = y * CORPUS.width + x;
  return Boolean(masks.get(key).charCodeAt(index >> 3) & (1 << (index & 7)));
}

function textField(value, allowEmpty) {
  return typeof value === "string" && value.length <= 300 && (allowEmpty || value.trim().length > 0);
}

function markValid(key, row) {
  return row && validLocation(key, row.x, row.y) && ["VV", "VH", "both"].includes(row.pol)
    && markedKinds.includes(row.kind) && ["high", "medium", "low"].includes(row.confidence)
    && textField(row.evidence, false) && typeof row.duplicate === "string"
    && (row.duplicate === "" || (row.duplicate !== key && allTiles.has(row.duplicate)
      && required.includes(row.duplicate)));
}

function recordValid(key, record) {
  if (!allTiles.has(key) || !record || !Array.isArray(record.marks)) return false;
  const visible = required.includes(key);
  const accepts = visible
    ? (record.status === "pending" && record.visibility === "" ||
       record.status === "complete" && visibilityChoices.includes(record.visibility))
    : record.status === "no_data" && record.visibility === "" && record.marks.length === 0;
  return accepts && textField(record.note, true)
    && record.marks.every((row) => markValid(key, row))
    && new Set(record.marks.map((row) => row.x + "," + row.y)).size === record.marks.length;
}

function currentKey() {
  return byId("source").value + "/" + byId("tile").value;
}

function changeSource(preferred) {
  const source = byId("source").value;
  const selector = byId("tile");
  selector.replaceChildren(...Object.entries(CORPUS.sources[source]).map(([key, item]) => {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = key + (item.valid_pixels ? "" : "（无数据）");
    return option;
  }));
  if (preferred) selector.value = preferred;
  else {
    const firstValid = Object.entries(CORPUS.sources[source]).find(([, item]) => item.valid_pixels > 0);
    if (firstValid) selector.value = firstValid[0];
  }
  paint();
}

function updateProgress() {
  const n = required.filter((key) => state.records[key].status === "complete").length;
  byId("progress").textContent = state.role + " 号读者，已完成 " + n + " / " + required.length + " 格";
  byId("finish").disabled = n !== required.length;
}

function paint() {
  if (!state) return;
  const key = currentKey();
  const [source, tile] = key.split("/");
  const item = CORPUS.sources[source][tile];
  const rec = state.records[key];
  byId("image").src = item.image;
  byId("image").alt = source + " " + tile + "，VV 和 VH 的全域与局部拉伸";
  byId("coverage").textContent = item.valid_pixels + " 个有效像元，"
    + ({pending: "待审", complete: "已审", no_data: "无数据"}[rec.status]);
  byId("visibility").value = rec.visibility;
  byId("tile-note").value = rec.note;
  byId("done").disabled = byId("add").disabled = byId("visibility").disabled =
    byId("tile-note").disabled = item.valid_pixels === 0;
  for (const id of ["x", "y", "pol", "kind", "confidence", "evidence", "duplicate"]) {
    byId(id).value = "";
    byId(id).disabled = item.valid_pixels === 0;
  }
  byId("pin").hidden = true;
  const list = byId("marks");
  list.replaceChildren(...rec.marks.map((row, index) => {
    const entry = document.createElement("li");
    entry.textContent = "(" + row.x + ", " + row.y + ") " + row.kind + " · " + row.confidence;
    const remove = document.createElement("button");
    remove.textContent = "删除标记";
    remove.addEventListener("click", () => { rec.marks.splice(index, 1); paint(); });
    entry.append(remove);
    return entry;
  }));
  updateProgress();
}

function fresh(role) {
  const records = {};
  for (const key of allTiles) {
    records[key] = {status: required.includes(key) ? "pending" : "no_data", visibility: "", note: "", marks: []};
  }
  state = {format: "44a7-review-v1", corpus_sha256: CORPUS.corpus_sha256, role, records};
  byId("workspace").hidden = byId("draft").disabled = byId("upload").disabled = false;
  byId("role").disabled = true;
  report("");
  changeSource();
  nextTile();
}

function nextTile() {
  const index = required.indexOf(currentKey());
  const candidate = [...required.slice(index + 1), ...required.slice(0, index + 1)]
    .find((key) => state.records[key].status === "pending");
  if (!candidate) return report("所有有数据格块均已浏览。");
  const [source, tile] = candidate.split("/");
  byId("source").value = source;
  changeSource(tile);
}

function exportFile(complete) {
  const data = { ...state, exported_as: complete ? "complete" : "draft" };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "44a7-" + state.role + "-" + data.exported_as + ".json";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

byId("role").addEventListener("change", (event) => { if (event.target.value) fresh(event.target.value); });
byId("source").addEventListener("change", () => { report(""); changeSource(); });
byId("tile").addEventListener("change", () => { report(""); paint(); });
byId("next").addEventListener("click", nextTile);
byId("draft").addEventListener("click", () => exportFile(false));
byId("finish").addEventListener("click", () => exportFile(true));
byId("image").addEventListener("click", (event) => {
  const bounds = byId("image").getBoundingClientRect();
  const x = Math.floor((event.clientX - bounds.left) * 656 / bounds.width);
  const y = Math.floor((event.clientY - bounds.top) * 686 / bounds.height);
  const origin = origins.find(([ox, oy]) => x >= ox && y >= oy && x < ox + 320 && y < oy + 320);
  if (!origin || !validLocation(currentKey(), x - origin[0], y - origin[1])) {
    report("所选像元无该源片的双极化有效观测。");
    return;
  }
  byId("x").value = x - origin[0];
  byId("y").value = y - origin[1];
  const pin = byId("pin");
  pin.style.left = 100 * (x + .5) / 656 + "%";
  pin.style.top = 100 * (y + .5) / 686 + "%";
  pin.hidden = false;
  report("");
});
byId("done").addEventListener("click", () => {
  const vis = byId("visibility").value;
  if (!visibilityChoices.includes(vis)) return report("请确认格块的影像可见性。");
  const record = state.records[currentKey()];
  Object.assign(record, {status: "complete", visibility: vis, note: byId("tile-note").value.trim()});
  paint();
  report("格块已标为完成。");
});
byId("add").addEventListener("click", () => {
  const key = currentKey();
  const mark = {x: byId("x").valueAsNumber, y: byId("y").valueAsNumber, pol: byId("pol").value,
    kind: byId("kind").value, confidence: byId("confidence").value,
    evidence: byId("evidence").value.trim(), duplicate: byId("duplicate").value.trim()};
  if (!markValid(key, mark)) return report("请填写完整观察，并确认标记位于有效像元。");
  const record = state.records[key];
  if (record.marks.some((r) => r.x === mark.x && r.y === mark.y)) {
    return report("此像元已有标记。");
  }
  record.marks.push(mark);
  paint();
  report("已保存至当前审阅。退出前请导出草稿。");
});
byId("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 4_000_000) throw new Error("记录文件超出大小限制。");
    const candidate = JSON.parse(await file.text());
    if (candidate.role !== state.role || candidate.format !== state.format
        || candidate.corpus_sha256 !== state.corpus_sha256) throw new Error("读者身份或盲审素材版本不一致。");
    const keys = Object.keys(candidate.records);
    if (keys.length !== allTiles.size || !keys.every((key) => recordValid(key, candidate.records[key]))) {
      throw new Error("审阅记录中的格块、状态或标记有误。");
    }
    state = {format: state.format, role: state.role, corpus_sha256: state.corpus_sha256,
      records: candidate.records};
    paint();
    report("已读取本人的记录。");
  } catch (error) {
    report(error.message);
  } finally {
    event.target.value = "";
  }
});

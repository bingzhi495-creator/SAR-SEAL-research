"""Compare historical retained RD alarm roles with independent civil charts and repeat coverage."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request, urlopen

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NIMASA = "https://nimasa.gov.ng/what-we-do/maritime-safety-security/hydrographic-services/"
WRECK = "https://www.scribd.com/document/446369821/07wknm20-week07-2020-compressed-pdf"
FORCADOS = "https://ijmir.edu.ng/index.php/ijmir/article/download/132/113#page=10"
DAYS = ("20200824", "20200910")
RADII = (50, 120, 200)
OFFICES = ("western_aerial", "western_sonar_unstated_projection", "central_wgs84", "eastern_dms")
DATE_RANGES = {
    "20200824": (4.782695, 4.622778, 7.378083, 6.883192),
    "20200910": (2.785323, 4.911831, 5.380716, 7.171513),
}


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.rows = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.rows = []
        elif self.rows is not None and tag == "tr":
            self.row = []
        elif self.row is not None and tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag == "table" and self.rows is not None:
            self.tables.append(self.rows)
            self.rows = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag in {"td", "th"} and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None


def decimal(source):
    values = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", source.replace('".', "."))]
    if len(values) != 3 or max(values[1:]) >= 60:
        raise ValueError("Invalid degrees/minutes/seconds")
    a, b, c = values
    return a + b / 60 + c / 3600


def points(page):
    parser = TableParser()
    parser.feed(page.decode("utf8"))
    headers = ("AC ID", "Sonar ID", "Contact Name", "S/N")
    outputs = {}
    backwards = Transformer.from_crs(32631, 4326, always_xy=True)
    for head, key in zip(headers, OFFICES, strict=True):
        [tab] = [tab for tab in parser.tables if any(row and row[0] == head for row in tab[:3])]
        group = []
        for row in tab:
            if not row:
                continue
            if key == OFFICES[0] and row[0].startswith("ACC"):
                group.append((decimal(row[2]), decimal(row[1])))
            elif key == OFFICES[1] and len(row) >= 4 and re.fullmatch(r"\d+\.\d+", row[1]):
                group.append(backwards.transform(float(row[1]), float(row[2])))
            elif key == OFFICES[2] and len(row) >= 8 and re.fullmatch(r"\d+\.\d+", row[1]):
                group.append((float(row[2]), float(row[1])))
            elif key == OFFICES[3] and row[0].isdigit():
                group.append((decimal(row[4]), decimal(row[3])))
        outputs[key] = np.asarray(group, dtype=float)
    if [len(outputs[key]) for key in OFFICES] != [8, 8, 9, 8]:
        raise ValueError("The official table changed")
    if any(not (np.isfinite(rows).all() and np.all((rows[:, 0] > 2) & (rows[:, 0] < 8)) and
                np.all((rows[:, 1] > 3) & (rows[:, 1] < 8))) for rows in outputs.values()):
        raise ValueError("Coordinates out of source region")
    return outputs


def fetch():
    req = Request(NIMASA, headers={"User-Agent": "Mozilla/5.0 (civil-research, archive audit)"})
    with urlopen(req, timeout=25) as response:
        payload = response.read(400_001)
        if response.status != 200 or len(payload) > 400_000:
            raise ValueError("Unusable official hydrographic response")
    archive = points(payload)
    canonical = sha256(json.dumps({key: rows.tolist() for key, rows in archive.items()},
                                 sort_keys=True).encode("utf8")).hexdigest()
    return archive, dict(source=NIMASA, status=200, canonical_public_coordinate_sha256=canonical,
                         parsed_rows={key: len(rows) for key, rows in archive.items()},
                         not_retained="full HTTP body, full chart coordinates")


def counted(role):
    return {name: int((role == name).sum()) for name in
            ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")}


def join(catalogue, tab, mask, origin, chart, bounds):
    transformer = Transformer.from_crs(4326, 32631, always_xy=True)
    result = {}
    for name, rows in catalogue.items():
        centres = np.column_stack(transformer.transform(*rows.T))
        west, south, east, north = bounds
        bbox = (rows[:, 0] >= west) & (rows[:, 0] <= east) & (rows[:, 1] >= south) & (rows[:, 1] <= north)
        report = {"records": len(rows), "nominal_sarscene_bbox_records": int(bbox.sum()),
                  "frozen_search_mask_centres": int(mask(centres).sum())}
        xyz, roles, reference, ref_role, lon_lat = tab
        assert np.allclose(xyz, np.column_stack(transformer.transform(*lon_lat.T)), atol=.0002)
        at_distance = cKDTree(centres).query(xyz)[0]
        ref_distance = cKDTree(centres).query(reference)[0]
        geometry = [chart.measure_geometry(xy, origin, mask) for xy in centres]
        report["radii"] = {}
        for radius in RADII:
            good_support = np.asarray([chart.groups_on_disk(site, radius)[2] for site in geometry], bool)
            linked = cKDTree(centres[good_support]).query(xyz)[0] <= radius
            distance = np.linalg.norm(xyz[:, None, :] - centres[None, :, :], axis=2)
            reference_distance = np.linalg.norm(reference[:, None, :] - centres[None, :, :], axis=2)
            nearest_old, nearest_index = cKDTree(reference).query(xyz)
            own_old = (roles == "explicit_nonship") & (ref_role[nearest_index] == "nonship") & (nearest_old <= 200)
            any_two = (distance <= radius) & (reference_distance[nearest_index] <= radius)
            report["radii"][radius] = dict(supported_disks=int(good_support.sum()),
                                          roles_any=counted(roles[at_distance <= radius]),
                                          roles_on_supported_disk=counted(roles[linked]),
                                          known_reference_roles=dict(Counter(ref_role[ref_distance <= radius])),
                                          explicit_nonship_with_both_alarm_and_nearest_original_ref_near_site=int((own_old & any_two.any(1)).sum()))
        result[name] = report
    return result


def repeated(alarm, shared, refs, masks, common, total, rank_count):
    by_day = [dict(shared=counted(r[1]), single_look=counted(all_tab[1][~other(all_tab[0])]))
              for r, all_tab, other in zip(shared, alarm, masks[::-1], strict=True)]
    shared_charged = sum(sum(x["shared"][k] for k in ("explicit_nonship", "unmatched")) for x in by_day)
    unambiguous = [xy[role == "explicit_nonship"] for xy, role in shared]
    side = [arr[role == "nonship"] for arr, role in refs]
    adjacency = common.role_adjacency(*shared)
    return dict(two_date_closed_support_area_km2=328.9196, by_date=dict(zip(DAYS, by_day, strict=True)),
                adjacency=adjacency["by_radius_m"],
                clear_reference_pairs=common.nonship_reference_adjacency(unambiguous, side, masks),
                controls=common.shifted_adjacency(*unambiguous, masks),
                residual_charged_if_all_shared_nonships_unknowns_removed_without_ship_loss=total-shared_charged,
                clear_common_nonship_removal_ceiling=rank_count)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    if (HERE / "results.json").exists() != opts.verify:
        parser.error("Use --verify only when the original receipt exists.")
    def load(path):
        return SimpleNamespace(**runpy.run_path(str(ROOT / path)))

    audit = load("west_retained_alarm_audit/study.py")
    catalogue, receipt = fetch()
    catalogue.update(
        ukho_wreck_843_2020=np.array([[3 + 23.106/60, 6 + 22.697/60]]),
        forcados_metocean_postdated=np.array([[5.349472, 5.341936]]),
        original_civil_chart_controls=np.array([[4+54.592/60, 5+44.563/60],
                                  [5+5.356/60, 5+32.88/60], [5+.27/60, 5+30.58/60]]),
    )
    initial_geometry = audit.geometry
    captured = []

    def capture(core, assoc, graph, rows):
        old = initial_geometry(core, assoc, graph, rows)
        captured.append((graph, rows))
        return old

    with TemporaryDirectory(prefix="west_retained_civil_", dir=opts.data) as temp:
        out = Path(temp)
        with patch.dict(audit.run.__globals__, geometry=capture):
            audit.run(opts.project, opts.data, out)
        for name in audit.FILES:
            if (out / name).read_bytes() != (audit.HERE / name).read_bytes():
                raise ValueError("The retained baseline changed")
    if len(captured) != 4:
        raise ValueError("Unexpected historical phase count")
    sys.modules.pop("audit", None)
    common = load("west_common_water_nonship_recurrence/recurrence.py")
    chart = load("west_chart_nonship_linkage/study.py")
    kept = {}
    from score_ground import mark_scene
    for day, (graph, rows) in zip(DAYS, captured[-2:], strict=True):
        fixed_rows, _, _, _, origin = common.archive.current_calls(opts.data, opts.project, day,
                    common.archive.read(ROOT / "paired_dense_teacher/thresholds.json")["locks"]["ordinary"], mark_scene)
        assert len(fixed_rows)
        mask = common.archive.mask_query(opts.data, day, origin)
        marked = graph.mark(rows)
        baseline_positions = graph.positions[[row[3] for row in marked]]
        mx, my, mz = baseline_positions.T
        ll = np.rad2deg(np.column_stack((np.arctan2(my, mx), np.arctan2(mz, np.hypot(mx, my)))))
        xy = np.column_stack(Transformer.from_crs(4326, 32631, always_xy=True).transform(*ll.T))
        known_xy, known_role = common.projected_reference(graph.events)
        roles = np.asarray([role for _, role, _, _ in marked])
        if not mask(xy).all() or len(xy) != len(rows):
            raise ValueError("Retained alarm no longer in the 20 m measured support")
        expected = audit.read(audit.HERE / "results.json")["association"][day]["radii"]["200"]["roles"]
        if counted(roles) != expected:
            raise ValueError("Retained roles do not match the duplicate handling in the released record")
        kept[day] = (xy, roles, mask, origin, known_xy, known_role, ll)
    alarm = [(o[0], o[1]) for o in kept.values()]
    bounds = dict(zip(DAYS, [common.EXPECTED_CELLS[d] for d in DAYS], strict=True))
    origins = [o[3] for o in kept.values()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        keys = list(pool.map(lambda a: common.measured_keys(opts.data, *a), zip(DAYS, origins, strict=True)))
    shared_cells = len(np.intersect1d(*keys, assume_unique=True))
    if bounds != dict(zip(DAYS, map(len, keys), strict=True)) or shared_cells != 822_299:
        raise ValueError("The two ordinary waveform masks changed")
    masks = [o[2] for o in kept.values()]
    shared = [common.common(p, mask) for p, mask in zip(alarm, masks[::-1], strict=True)]
    refs = [(o[4], o[5]) for o in kept.values()]
    recurrence = repeated(alarm, shared, refs, masks, common, 439,
                            sum(int((role == "explicit_nonship").sum()) for _, role in shared))
    table = {day: join(catalogue, (xy, role, ref_xy, ref_role, ll), mask, origin, chart, DATE_RANGES[day])
             for day, (xy, role, mask, origin, ref_xy, ref_role, ll) in kept.items()}
    result = dict(input=audit.digest(audit.HERE / "results.json"), reference=receipt,
                  protocol=audit.digest(HERE / "PROTOCOL_ZH.md"), dated_wreck_source=WRECK,
                  metocean_source=FORCADOS, role_recurrence=recurrence,
                  archive_linkage_sensitivity=table, formal_confirmation_scored=False, optimizer_updates=0)
    payload = common.serialize(result)
    target = HERE / "results.json"
    if opts.verify:
        if target.read_bytes() != payload:
            raise ValueError("Independent replay disagrees")
        (HERE / "verification.json").write_bytes(common.serialize(
            dict(byte_exact=True, sha256=sha256(payload).hexdigest(), formal_confirmation_scored=False)))
    else:
        target.write_bytes(payload)
    print(sha256(payload).hexdigest(), flush=True)


if __name__ == "__main__":
    main()

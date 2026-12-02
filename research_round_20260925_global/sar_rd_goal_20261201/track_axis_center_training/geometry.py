"""Recover track axes from public Sentinel-1 GRD tie points, without object data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
DAYS = ("20200719", "20200724")


def ties(xml, epsg):
    root = ET.parse(xml).getroot()
    by_col = defaultdict(list)
    project = Transformer.from_crs(4326, epsg, always_xy=True)
    for node in root.findall(".//geolocationGridPoint"):
        x, y = project.transform(float(node.findtext("longitude")), float(node.findtext("latitude")))
        by_col[int(node.findtext("pixel"))].append((int(node.findtext("line")), -y, x))
    directions = []
    for pts in by_col.values():
        pairs = np.diff(np.asarray(sorted(pts)), axis=0)
        assert (pairs[:, 0] > 0).all()
        delta = pairs[:, 1:]
        directions.extend(delta / np.linalg.norm(delta, axis=1, keepdims=True))
    vectors = np.asarray(directions)
    mean = np.median(vectors, axis=0)
    axis = mean / np.linalg.norm(mean)
    residual = np.degrees(np.arctan2(vectors[:, 1]*axis[0]-vectors[:, 0]*axis[1], vectors @ axis))
    assert len(vectors) >= 10 and np.max(np.abs(residual)) < 5
    return axis, [float(x) for x in (residual.min(), residual.max())], len(vectors)


def main(study):
    result = {}
    for day in DAYS:
        folder = study / "teacher_cohort_overlap/private" / day
        geometry = json.loads((folder/"official/image.json").read_text())
        assert geometry["affine"][:2] == [10., 0.] and geometry["affine"][3:5] == [0., -10.]
        annotations = folder/"product.SAFE/annotation"
        axes = {}
        for pol in ("vh", "vv"):
            xml, = annotations.glob(f"*-grd-{pol}-*.xml")
            axis, span, count = ties(xml,geometry["epsg"])
            axes[pol] = axis
        diff = float(np.linalg.norm(axes["vh"] - axes["vv"]))
        assert diff < 0.002
        step = np.array([0,-1,1,-2,2,-3,3,-4,4,-5,5])
        offsets = np.rint(step[:,None]*axes["vh"]).astype(int)
        cross = np.stack((-offsets[:,1],offsets[:,0]),axis=1)
        assert len(np.unique(offsets,axis=0))==len(step)
        assert np.array_equal(np.sum(offsets**2,1),np.sum(cross**2,1))
        result[day]=dict(epsg=geometry["epsg"],tiepoint_segments_per_pol=count,
            along_rc_unit=axes["vh"].tolist(),between_pol_unit_vector_distance=diff,
            vv_direction_residual_degrees_range=span,along_cells=offsets.tolist(),cross_cells=cross.tolist(),
            maximum_center_distance_m=float(np.linalg.norm(offsets,axis=1).max()*20))
    (HERE/"geometry.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",type=Path)
    main(parser.parse_args().study)


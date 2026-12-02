"""Independent corner test and graph-matching count for every public result cell."""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

from admit import HERE,DATA


def run(cache):
    project=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
    sys.path.insert(0,str(project/"denmark_sar_teacher/private/geodeps"))
    from pyproj import Transformer
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from scipy.sparse import csr_matrix
    summary=json.loads((HERE/"association.json").read_bytes())
    assert sha256((cache/"water_blind.npz").read_bytes()).hexdigest()==summary["blind_positions_sha256"]
    project_point=Transformer.from_crs(4978,32617,always_xy=True)
    to_xy=Transformer.from_crs(4326,32617,always_xy=True)
    with np.load(cache/"plane_cache.npz") as z:
        xyz=z["xyz"];basis=z["basis"];h=float(z["spacing"])/2
    with np.load(cache/"water_domain.npz") as z:
        xy=np.stack([z["center_x"],z["center_y"]],axis=-1);eligible=z["scoreable"]
    eligible_xyz=xyz[eligible];tree=cKDTree(xy[eligible])
    corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])@basis*h
    def covered(point):
        _,indices=tree.query(point,k=9)
        for center in eligible_xyz[indices]:
            a,b,_=project_point.transform(*(center+corners).T)
            if Polygon(np.column_stack((a,b))).covers(Point(point)):
                return True
        return False
    views=0;tables=0
    with np.load(cache/"water_blind.npz") as blind:
        for clock,filename in (("short_aperture","anonymous_short_reference.npz"),("full_acquisition","anonymous_reference.npz")):
            with np.load(DATA/filename) as z:
                for rule,group in summary["cases"][clock]["reference_rules"].items():
                    ll=z[rule+"_ll"]
                    refs=[point for point in zip(*to_xy.transform(*ll.T)) if covered(point)] if len(ll) else []
                    assert len(refs)==group["inside_searched_cells"]
                    views+=1
                    for arm,subset in group["scores"].items():
                        points=blind[arm][:,1:]
                        for value,stored in subset.items():
                            if len(points) and len(refs):
                                graph=np.array([[np.linalg.norm(p-r)<=int(value) for p in points] for r in refs])
                                m=int((maximum_bipartite_matching(csr_matrix(graph),perm_type="column")>=0).sum())
                            else:
                                m=0
                            assert [m,len(refs)-m,len(points)-m]==[stored[s] for s in ("matched","missed","unassociated_alarms")]
                            tables+=1
    return dict(independent_reference_admissions=views,exact_replayed_tables=tables,
                independent_geometry="Admit by explicit individual projected cell around neighbor centers",
                alternative_matching="Maximum bipartite matching on sparse gate adjacency",
                verified_positions_sha256=summary["blind_positions_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path)
    result=run(p.parse_args().cache)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

"""Join historical civil AIS only to completed blind ocean grids and return aggregate local ranks."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point,shape
from shapely.ops import unary_union
from shapely.prepared import prep

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from ais_range import position
from ais_extent import collect
from acquire import save
from range_support import GEO
sys.path.append(str(HERE.parent/"tools_local"))
from pyproj import Transformer
from datetime import datetime


def aggregate(obs):
    return dict(evaluable=len(obs),at_or_above_p95=int(sum(r>=.95 for r in obs)),
                median_percentile=round(100*float(np.median(obs)),1) if obs else None)


def grid(group,step,catalogue=HERE,directory=LOCAL):
    cat=json.loads((catalogue/f"blind_{group}_{step*10}.json").read_text())
    allxy=[]
    values=defaultdict(list)
    for part in cat["parts"]:
        data=np.load(directory/f"sea_{part['suffix']}.npz")
        mask=data["mask"]
        allxy.append(data["xy"])
        for channel in ("power","reference"):
            a=data[channel]
            values[(channel,"centre")].extend(a[mask])
            moving=np.full_like(a,np.nan)
            # The maximum is valid only if every one of the five cells is a valid sea cell in this GRD slice.
            if a.shape[0] >= 5:
                windows=np.lib.stride_tricks.sliding_window_view(a,5,axis=0)
                moving[2:-2]=np.max(windows,axis=-1)
            values[(channel,"along_azimuth_corridor")].extend(moving[mask])
    return np.concatenate(allxy),{k:np.array(x) for k,x in values.items()}


def rank(value,background):
    return float((np.count_nonzero(background<value)+.5*np.count_nonzero(background==value))/len(background))


def main(zip_path):
    for group in (1,4):
        for step in (12,32):
            assert (HERE/f"blind_{group}_{step*10}.json").exists()
    features=json.loads(GEO.read_text())["features"]
    polygons={g:shape(features[g]["geometry"]) for g in (1,4)}
    tracks,crc=collect(zip_path,prep(unary_union(list(polygons.values())).envelope.buffer(.05)))
    project=Transformer.from_crs(4326,32633,always_xy=True)
    seen=set()
    counts=Counter()
    output={}
    for g,p in polygons.items():
        attrs=features[g]["properties"]
        times=[datetime.fromisoformat(attrs[k]).timestamp() for k in ("raw_start","raw_end")]
        mids=.5*sum(times)
        candidates=[]
        for ident,points in tracks.items():
            pt=position(points,mids)
            if pt is not None and p.covers(Point(pt)):
                candidates.append(project.transform(*pt))
                seen.add(ident)
                counts[ident]+=1
        for step in (12,32):
            xy,values=grid(g,step)
            tree=cKDTree(xy)
            stats=defaultdict(list)
            concurrence=Counter()
            reasons=Counter()
            geo=0
            for coord in candidates:
                dist,idx=tree.query(coord)
                if dist>.75*np.sqrt(2)*step*10:
                    reasons["no_eligible_sea_cell_within_tolerance"]+=1
                    continue
                geo+=1
                # Fix the local reference annulus around the assigned grid center on both channels.
                around=np.asarray(tree.query_ball_point(xy[idx],2500))
                around=around[np.linalg.norm(xy[around]-xy[idx],axis=1)>=750]
                for op in ("centre","along_azimuth_corridor"):
                    pair=[]
                    for c in ("power","reference"):
                        val=values[c,op][idx]
                        bg=values[c,op][around]
                        bg=bg[np.isfinite(bg)]
                        if not np.isfinite(val):
                            reasons[f"{c}_{op}_incomplete_candidate_support"]+=1
                            continue
                        if len(bg)<16:
                            reasons[f"{c}_{op}_insufficient_background"]+=1
                            continue
                        r=rank(val,bg)
                        stats[c,op].append(r)
                        pair.append(r>=.95)
                    if len(pair)==2:
                        concurrence[op+"_paired"]+=1
                        concurrence[op+"_both_high"]+=int(all(pair))
            output[f"{g}_{step*10}"]=dict(burst=g,grid_spacing_m_approx=step*10,
                eligible_sea_cells=len(xy),candidates_bracketed_in_official_focused_polygon=len(candidates),
                candidates_on_eligible_sea_grid=geo, exclusions=dict(reasons),
                results={c:{op:aggregate(stats[c,op]) for op in ("centre","along_azimuth_corridor")}
                         for c in ("power","reference")},paired=dict(concurrence))
    save(HERE/"result.json",dict(official_ais_crc32=crc,across_two_bursts_unique_candidates=len(seen),
         candidate_burst_pairs=sum(counts.values()),repeated_candidate_ids_across_bursts=sum(n>1 for n in counts.values()),
         object_labels="unverified; rank relative to local sea responses only",scopes=output))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("official_daily_ais_zip",type=Path)
    main(p.parse_args().official_daily_ais_zip)

"""Report potentially repeated background samples using blind lattice geometry only."""
import argparse
import numpy as np
from scipy.spatial import cKDTree
from background import OUT,OLD,NEW,source,read,save


def run(indices):
    previous=[]
    previous_draw=[]
    result=[]
    for i in indices:
        catalogue,folder=source(i)
        obs=read(catalogue/f"blind_{i}_120.json")
        points=[]
        groups=[]
        for p,part in enumerate(obs["parts"]):
            with np.load(folder/f"sea_{part['suffix']}.npz",allow_pickle=False) as data:
                xy=data["xy"]
            if len(xy)!=part["eligible_ocean_grid_cells"]:
                raise ValueError("Blind grid index and part size differ")
            points.append(xy)
            groups.extend([p]*len(xy))
        xy=np.concatenate(points) if points else np.empty((0,2))
        report=dict(group=i,grid_centres=len(xy),parts=len(points),
            cross_part_neighbour_pairs_within_30m=0,grid_centres_in_cross_part_pairs=0,
            centres_with_an_earlier_group_within_30m=0,drawn_centres_with_an_earlier_group_within_30m=0,
            drawn_centres_with_previously_drawn_background_within_30m=0)
        if len(xy):
            pair=cKDTree(xy).query_pairs(30,output_type="ndarray")
            parent=np.asarray(groups)
            cross=pair[parent[pair[:,0]]!=parent[pair[:,1]]]
            report["cross_part_neighbour_pairs_within_30m"]=len(cross)
            report["grid_centres_in_cross_part_pairs"]=len(np.unique(cross))
            samp=np.random.default_rng(20261201+31*i).choice(len(xy),size=min(len(xy),2048),replace=False)
            if previous:
                close=cKDTree(np.concatenate(previous)).query(xy,k=1,distance_upper_bound=30)[0]<np.inf
                report["centres_with_an_earlier_group_within_30m"]=int(close.sum())
                report["drawn_centres_with_an_earlier_group_within_30m"]=int(close[samp].sum())
                actual=cKDTree(np.concatenate(previous_draw)).query(xy[samp],k=1,distance_upper_bound=30)[0]<np.inf
                report["drawn_centres_with_previously_drawn_background_within_30m"]=int(actual.sum())
            previous.append(xy)
            previous_draw.append(xy[samp])
        result.append(report)
    return dict(cohort=list(indices),tolerance_m=30,interpretation="one quarter grid spacing; near-repeat in location, not verified identical measurements",
        total_centres=sum(v["grid_centres"] for v in result),
        summed_centres_near_earlier_group=sum(v["centres_with_an_earlier_group_within_30m"] for v in result),
        summed_sampled_centres_near_earlier_group=sum(v["drawn_centres_with_an_earlier_group_within_30m"] for v in result),
        summed_drawn_centres_near_earlier_draws=sum(v["drawn_centres_with_previously_drawn_background_within_30m"] for v in result),
        total_cross_part_pairs=sum(v["cross_part_neighbour_pairs_within_30m"] for v in result),groups=result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cohort",choices=("old","new"))
    which=cli.parse_args().cohort
    save(OUT/f"overlap_{which}.json",run(OLD if which=="old" else NEW))

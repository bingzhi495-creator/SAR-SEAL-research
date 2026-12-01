"""Independently replay the point associations and compare anonymous matched identities."""
from collections import Counter
import itertools

from run import OUT, ROOT, LOCAL, MODES, DATES, read, write
from paired_detector.check import project, coordinates, reference, lock, checkpoint, score_calls
from shapely.geometry import shape
from shapely.prepared import prep


def half_cut(rows, n):
    hits = 0
    for cut, group in itertools.groupby(rows, key=lambda row:row[0]):
        hits += sum(tag=="tp" for _,tag,_ in group)
        if 2*hits >= n:
            return cut
    return None


def audit():
    output = {}
    cutoffs = read(OUT/"thresholds.json")
    cutoffs["paired"] = read(OUT/"pair_thresholds.json")
    for date in DATES.values():
        original = read(OUT/(date+"_results.json"))
        extended = read(OUT/(date+"_pair.json"))["by_coast"]
        scene, folder, pieces, geo = project(date)
        scores = {k:coordinates(geo,boxes=read(LOCAL/k/(date+".json"))) for k in (*MODES,"paired")}
        output[date] = {}
        for coast,models in original.items():
            models["paired"]=extended[coast]
            water, = read(folder/("water_"+coast+".geojson"))["features"]
            sea = prep(shape(water["geometry"]))
            area = water["properties"]["area_km2"]
            ships = reference(folder/"source.csv",{scene:sea})[scene]
            n = sum(r["role"]=="ship" for r in ships)
            groups={}
            checked = Counter()
            for k,predictions in scores.items():
                linked=[(i,*r) for i,r in enumerate(predictions) if pieces[r[2]].covers(r[3]) and sea.covers(r[3])]
                rows, assigned = score_calls(ships,linked)
                if date == DATES["calibrate"] and coast=="ne":
                    assert dict(lock(rows,n,area), half=half_cut(rows,n))==cutoffs[k]
                assert models[k]["reference_ships"]==n and models[k]["area_km2"]==area
                assert len(set(assigned.values()))==models[k]["all_candidate_tp"]
                groups[k]={"all":set(assigned.values())}
                for name,cut in cutoffs[k].items():
                    point=models[k]["workpoints"][name]
                    if cut is None:
                        assert point is None
                        checked["undefined"]+=1
                        continue
                    checkpoint(rows,cut,n,area,point)
                    groups[k][name]={assigned[i] for s,t,i in rows if t=="tp" and s>=cut}
                    checked["verified"]+=1
            comparisons={}
            for a,b in (("vh","vv"),("vh","dual"),("vh","paired"),("vv","paired"),("dual","rotated")):
                comparisons[a+"_vs_"+b]={}
                for pt in sorted(set(groups[a])&set(groups[b])):
                    u,v=groups[a][pt],groups[b][pt]
                    comparisons[a+"_vs_"+b][pt]=dict(common=len(u&v),only_first=len(u-v),
                                                       only_second=len(v-u),neither=n-len(u|v))
            output[date][coast]=dict(counts=dict(checked), paired_reference_counts=comparisons)
    write(OUT/"recheck.json",output)


if __name__=="__main__":
    audit()

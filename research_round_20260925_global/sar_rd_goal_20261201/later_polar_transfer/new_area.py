"""Apply the historical thresholds to August 24's portion outside all five training SAFE footprints."""
import sys
from types import SimpleNamespace
from sources import OUT,LOCAL,ROOT,read,save
from transfer import scores,MODELS
sys.path.insert(0,str(ROOT/"tools_local"))
from shapely.geometry import shape
from shapely.ops import unary_union,transform
from shapely.prepared import prep
from third_development_footprint.admit import safe_coverage
from make_searchable_sea import TO_METERS
from equal_budget_flights.score import fixed
from score_ground import geocode,mark_scene,reference_by_product


def run():
    date="20200824"
    fp=ROOT/"later_acquisitions"/date/"private"
    roots=read(ROOT/"rolling_origin/geometry_summary.json")["accepted_products"]
    assert len(roots)==5
    training=unary_union([safe_coverage(s) for s in roots])
    pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(fp/"searchable.geojson")["features"]}
    scene=read(fp/"selection.json")["product"]
    result={}
    for coast in ("ne","gshhg"):
        f,=read(fp/("water_"+coast+".geojson"))["features"]
        sea=shape(f["geometry"]).difference(training)
        area=transform(TO_METERS,sea).area/1e6
        region={scene:prep(sea)}
        events=reference_by_product(fp/"source.csv",region)[scene]
        n=sum(role=="ship" for role,_ in events)
        check=read(OUT/"overlap.json")[date][coast]
        assert abs(area-check["outside_training_full_safe_km2"])<1e-6 and n==check["reference_counts_outside_training_full_safe"]["ship"]
        result[coast]=dict(ships=n,area_km2=area,models={})
        for mode in MODELS:
            cfg=SimpleNamespace(validation=fp/"native",safe=ROOT/"engineering_local/safe_annotations",
                                format="projected",predictions=LOCAL/date/(mode+".json"))
            calls=geocode(cfg,region,pieces,expected_charts=len(pieces)).get(scene,[])
            marks,_=mark_scene(events,calls)
            result[coast]["models"][mode]={k:fixed(marks,n,area,t) for k,t in scores()[mode].items()}
    save(OUT/"august_new_area.json",result)


if __name__=="__main__":
    run()

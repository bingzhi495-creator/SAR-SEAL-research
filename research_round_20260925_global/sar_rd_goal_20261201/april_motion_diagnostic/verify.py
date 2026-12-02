"""Compare the same physical formula across native projectors at synthetic sites, and audit counts."""
import numpy as np
from cohort import HERE,ROOT,FROM_WGS,TO_WGS,EPOCH,precise_orbit,make_site,read,write,old,GEO


def cross_check():
    orbit=precise_orbit()
    shift=old.EPOCH.timestamp()-EPOCH.timestamp()
    def october_relative_orbit(t,nu=0):
        return orbit(t+shift,nu)
    lag=.006
    t=EPOCH.timestamp()+15
    db=[];ground=[]
    # Fixed synthetic directions and positions, chosen independently of the archive.
    for lon,lat in ((9.,55.),(10.,56.),(11.,57.)):
        for v in ([0.,0.],[3.,-2.],[-1.,5.],[-3.,2.]):
            v=np.asarray(v)
            a=make_site(0,t,np.array(FROM_WGS.transform(lon,lat)),v,orbit,lag,5.405e9)
            b=old.make_site(0,t,np.array(old.G2P.transform(lon,lat)),v,october_relative_orbit,lag,5.405e9)
            da,db2=a.delta(v),b.delta(v)
            db.append(float(np.linalg.norm(da-db2)))
            ll1=TO_WGS.transform(*a.project_delta(da));ll2=old.P2G.transform(*b.project_delta(db2))
            ground.append(float(GEO.inv(*ll1,*ll2)[2]))
    assert max(db)<1e-4 and max(ground)<.01
    return dict(synthetic_sites_and_directions=len(db),largest_displacement_difference_m=max(db),
                largest_resulting_ground_difference_m=max(ground))


def main():
    qa=read(HERE/"physical.json");data=read(HERE/"results.json")
    previous=read(HERE.parent/"scandinavia_candidate_union/results_20240403.json")
    test=cross_check()
    assert data["original_reference_count"]==qa["reference_count"]==34
    assert data["number_of_wrong_pairings"]==data["usable_velocity"]-1
    for name in data["stationary"]["arms"]:
        for mode in ("stationary","physical","reverse"):
            a=data[mode]["arms"][name]
            assert 0<=a["matched_120m"]<=a["matched_200m"]<=a["matched_240m"]<=data["usable_velocity"]
        for rad in (120,200,240):
            assert data["original_static_all_34"][name][str(rad)]==previous["scores"][name][str(rad)]["matches"]
    test["all_original_static_counts_match"]=True
    test["october_motion_rule_reused_without_fitting"]=True
    write(HERE/"verification.json",test)


if __name__=="__main__":
    main()



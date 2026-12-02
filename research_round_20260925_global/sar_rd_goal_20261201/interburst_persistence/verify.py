"""Directly recalculate local contrasts and anonymous reference counts on the two dates."""
import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import study


def surfaces(day):
    meta, folder=study.ex.domain(day)
    out={}
    for entry in meta["parts"]:
        g=entry["group"]
        clouds=[]
        for part in entry["parts"]:
            suffix=f"{g}_12_{part['part']}" if day==study.DAYS[0] else part["suffix"]
            with np.load(folder/str(g)/f"sea_{suffix}.npz",allow_pickle=False) as f:
                m=f["mask"];a=f["power"]; b=f["reference"]
                good=m&(a>0)&np.isfinite(a)&(b>0)&np.isfinite(b)
                xy=np.zeros((*m.shape,2)); xy[m]=f["xy"]
            dense=good.astype(float)
            ring=np.rint(169*uniform_filter(dense,13,mode="constant")-25*uniform_filter(dense,5,mode="constant")).astype(int)
            core=minimum_filter(good,3,mode="constant")&(ring>=100)
            assert int(core.sum())==part["searched_cells"]
            db=np.zeros(a.shape)
            db[good]=10*np.log10(a[good])
            rs,cs=np.where(core)
            clouds.append((xy[core],rs,cs,good,db))
        xs=np.concatenate([v[0] for v in clouds])
        out[g]=(clouds,cKDTree(xs),np.cumsum([len(v[0]) for v in clouds]))
    return out


def direct(data,point):
    clouds,tree,end=data
    near,idx=tree.query(point)
    assert near<=90
    ids=sorted(tree.query_ball_point(point,200))
    values=[]
    for i in ids:
        k=np.searchsorted(end,i,side="right")
        xy,rows,cols,good,db=clouds[k]
        idx=i-(end[k-1] if k else 0)
        r,c=rows[idx],cols[idx]
        ya,yb=max(0,r-6),min(db.shape[0],r+7)
        xa,xb=max(0,c-6),min(db.shape[1],c+7)
        yy,xx=np.ogrid[ya:yb,xa:xb]
        select=good[ya:yb,xa:xb] & ((abs(yy-r)>2)|(abs(xx-c)>2))
        ring=db[ya:yb,xa:xb][select]
        assert len(ring)>=100
        values.append((db[r,c]-np.mean(ring))/np.std(ring))
    return float(max(values)),len(values)


def assess(day):
    old=study.ex.read(study.HERE/f"results_{day}.json")
    blind=study.ex.read(study.HERE/f"blind_{day}.json")
    surfaces_=surfaces(day)
    radios=study.ex.ordinary_references(day)
    reference_counts=np.zeros((2,4),dtype=int)
    for contacts in radios.values():
        if len(contacts)==1:continue
        assert len(contacts)==2
        a,b=sorted(contacts)
        mid=(contacts[a]+contacts[b])/2
        for k,(xa,xb) in enumerate(((mid,mid),(contacts[a],contacts[b]))):
            p,q=direct(surfaces_[a],xa)[0],direct(surfaces_[b],xb)[0]
            reference_counts[k]+=np.array([1,p>=4,q>=4,min(p,q)>=4])
    for k,n in enumerate(("stationary_midpoint","two_own_times")):
        row=old[n]
        assert reference_counts[k].tolist()==[row["eligible"],row["first_z4"],row["second_z4"],row["both_z4"]]
    checked=0; errors=[]; all1=[]; all2=[]; all3=[]
    with np.load(study.WORK/f"atlas_{day}.npz",allow_pickle=False) as z:
        for item in blind["pairs"]:
            a,b=item["groups"]
            data=z[f"p_{a}_{b}"]
            for j in np.linspace(0,len(data)-1,9,dtype=int):
                xy=data[j,:2]
                for g,col in ((a,2),(b,9)):
                    value,count=direct(surfaces_[g],xy)
                    errors.append(abs(value-data[j,col]))
                    assert count==data[j,col+6]
                    checked+=1
            all1.extend(data[:,2]);all2.extend(data[:,9]);all3.extend(np.roll(data[:,9],len(data)//2))
    assert max(errors)<1e-5
    for scores,report in ((all2,blind["pooled"]),(all3,blind["pooled_shifted_second"])):
        r=np.corrcoef(rankdata(all1),rankdata(scores))[0,1]
        assert abs(r-report["z_spearman"])<1e-12
        assert int(((np.array(all1)>=4)&(np.array(scores)>=4)).sum())==report["both_z4"]
    controls=old["control_comparisons"]
    assert len({v["total_controls"] for v in controls.values()})==1
    for k,v in controls.items():
        assert all(x==64 for x in v["counts_per_reference"])
        assert len(v["counts_per_reference"])==len([c for c in radios.values() if len(c)>1])
    return dict(checked_real_grid_windows=checked,raw_ring_max_abs_z_error=max(errors),
                direct_counts_stationary_and_separate_positions=reference_counts.tolist(),
                source_masks_and_all_full_atlas_rank_correlations_reproduced=True,
                equal_control_counts_checked=True)


if __name__=="__main__":
    result={day:assess(day) for day in study.DAYS}
    study.write(study.HERE/"verification.json",result)

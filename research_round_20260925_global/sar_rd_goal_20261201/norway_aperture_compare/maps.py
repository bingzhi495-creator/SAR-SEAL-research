"""Project both apertures on the identical preselected ground cells without vessel positions."""
import argparse
import sys
import numpy as np
from scipy.stats import spearmanr

from spectra import HERE,LOCAL,ROOT,old,read,save
from projector import project
import map as original
sys.path.insert(0,str(ROOT/"denmark_rd_blind_search"))
from search import score_grid,ring_sum


def compare(a,b):
    rho=float(spearmanr(a,b).statistic)
    aa=a>=np.percentile(a,95);bb=b>=np.percentile(b,95)
    return dict(spearman=rho,overlap_top_five_percent=int(np.count_nonzero(aa&bb)),
                rd_top=int(aa.sum()),focused_top=int(bb.sum()),overlap_over_focused=float(np.count_nonzero(aa&bb)/bb.sum()))


def run(group,terrain):
    root=old.CACHE/str(group)
    p64=np.load(root/"power.npy",mmap_mode="r",allow_pickle=False)
    p128=np.load(LOCAL/f"p128_{group}.npy",mmap_mode="r",allow_pickle=False)
    a=read(root/"clock.json");b=read(LOCAL/f"clock_{group}.json")
    packet=read(root/"headers.json")["attributes"]["metadata"]
    _,orb=original.orbit()
    _,water,land=original.geometry(group)
    parts={}
    for xml in original.annotations():
        name=xml.parent.name;suffix=name[-4:]
        url=original.S3+original.S3ROOT+name+"/measurement/iw-vh.tiff"
        grid=original.subsample(xml,land if terrain=="land" else water,lambda rows,cols:original.intensity(url,rows,cols))
        if grid is None:continue
        valid,xyz,focus,_,_=grid
        if not valid.any():continue
        if terrain=="land":
            sel=np.linspace(0,xyz.shape[1]-1,min(4096,xyz.shape[1]),dtype=int)
            xyz=xyz[:,sel]
        params=original.prescription(packet,xml)
        fields,support,drift=project(p64,p128,xyz,a,b,params,orb,controls=terrain=="land")
        # This pass previously had complete slant coverage. The set of four subpoints
        # must actually be supported in all original/common frames for both lengths.
        assert np.all(support[0]==85) and np.all(support[1]==81)
        rec=dict(cells=xyz.shape[1],all_original_85_and_common_81=True,within_window_doppler_change=drift)
        if terrain=="land":
            observed=focus[valid][sel]
            rec["correlation"]={ap:{mode:float(spearmanr(out,observed).statistic) for mode,out in dd.items()}
                                for ap,dd in fields.items()}
            history=read(HERE.parent/"norway_rd_search"/f"land_{group}.json")["parts"]
            prev,=[m for m in history if m["suffix"]==suffix]
            assert abs(rec["correlation"]["old64"]["signed"]-prev["spearman_with_grd"]["signed"])<1.e-9
        else:
            with np.load(root/f"sea_{suffix}.npz",allow_pickle=False) as m:
                core,oldval=m["core"],m["power"]
                assert np.array_equal(valid,m["mask"]) and np.array_equal(focus[valid],m["reference"][valid])
            imgs={}
            for ap,dd in fields.items():
                img=np.full(valid.shape,np.nan);img[valid]=dd["signed"];imgs[ap]=img
                assert np.isfinite(img[valid]).all() and (img[valid]>0).all()
            diff=np.abs(imgs["old64"][valid]-oldval[valid])
            maxrel=float(np.max(diff/oldval[valid]))
            rec.update(core_count=int(core.sum()),all_original_64_projected_cells_max_relerr=maxrel)
            assert maxrel<1.e-7
            if core.any():
                count=ring_sum(valid.astype("i4"))
                ref=score_grid(focus,valid,core,count)[core]
                rec["local_contrast_top_tail"]={ap:compare(score_grid(img,valid,core,count)[core],ref) for ap,img in imgs.items()}
                rec["intensity_correlation"]={ap:float(spearmanr(img[core],focus[core]).statistic) for ap,img in imgs.items()}
            np.savez(LOCAL/f"water_{group}_{suffix}.npz",**imgs)
        parts[suffix]=rec
    assert parts
    save(f"{terrain}_{group}.json",dict(group=group,terrain=terrain,used_vessel_positions=False,parts=parts))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("group",type=int);parser.add_argument("terrain",choices=("land","water"))
    args=parser.parse_args();run(args.group,args.terrain)

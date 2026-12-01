"""Directly check raw signal neighborhoods, tiled coverage and cross-view ship association."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from scan import CHUNK, HERE, dump, geolibs, geometry, read, referenced

def audit_day(day,folder):
    Affine,_,geometry_mask,_,_,_,_=geolibs()
    stage,_,official,_,_,grid,sea,_,_=geometry(day)
    _,events,base,inverse=referenced(day,folder)
    index=read(folder/"grid.json")
    known=read(HERE/(day+".json"))
    arrays=[np.load(p,mmap_mode="r",allow_pickle=False) for p in
        (stage/"raw/VH_dB.npy",official/"VH_dB.npy",stage/"support.npy",official/"VH_physical.npy")]
    counts,errors=0,[]
    for j,name in enumerate(index["files"]):
        with np.load(folder/name,allow_pickle=False) as z:
            a,b,hh,ww=z["core"]
            r0,c0=z["offset"]
            rr,cc=np.where(z["domain"][a:a+hh,b:b+ww])
            counts+=len(rr)
            if j%8:
                continue
            i=len(rr)//2
            r,c=r0+a+rr[i],c0+b+cc[i]
            if min(r,c)<10:
                continue
            rr2,cc2=2*(r-10),2*(c-10)
            slab=np.s_[rr2:rr2+42,cc2:cc2+42]
            rd,fo,support,phys=(x[slab] for x in arrays)
            if rd.shape!=(42,42):
                continue
            water=geometry_mask([sea],(42,42),grid*Affine.translation(cc2,rr2),invert=True)
            mask=water & (support!=0)&(phys!=0)&(rd!=-32768)&(fo!=-32768)
            common=mask[::2,::2]&mask[1::2,::2]&mask[::2,1::2]&mask[1::2,1::2]
            assert common[10,10] and common.sum()>=100
            for key,x in (("rd",rd),("focused",fo)):
                p=np.power(10.,np.where(mask,x,0).astype(float)/10)
                q=(p[::2,::2]+p[1::2,::2]+p[::2,1::2]+p[1::2,1::2])/4
                db=10*np.log10(np.maximum(q,1e-20))
                score=np.clip((db[10,10]-db[common].mean())/max(db[common].std(),.5),-6,6)
                errors.append(abs(float(z[key][r-r0,c-c0])-score))
    assert counts==index["cells"] and max(errors)<.002
    refs=np.asarray([p for kind,p in events if kind=="ship"])
    tree=cKDTree(refs)
    hits, extra = {},{}
    with np.load(folder/"calls.npz",allow_pickle=False) as tracks:
        for k in ("rd_position","focused_position"):
            t=read(HERE/"source.json")["source_held"]["position"]["threshold"]
            raw=tracks[k]
            s,r,c=raw[raw[:,0]>=t].T
            assert np.all(np.diff(s)<=0)
            lon,lat=np.deg2rad(inverse.transform(*(base*(c+.5,r+.5))))
            xyz=6371008.8*np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
            d=cKDTree(xyz).sparse_distance_matrix(tree,200,output_type="coo_matrix")
            graph=csr_matrix((np.ones(d.nnz), (d.row,d.col)),shape=d.shape)
            max_tp=int((maximum_bipartite_matching(graph,perm_type="column")>=0).sum())
            used=set()
            for pos in xyz:
                nearby=sorted((i for i in tree.query_ball_point(pos,200) if i not in used),
                              key=lambda i:np.linalg.norm(refs[i]-pos))
                if nearby:
                    used.add(nearby[0])
            fixed=known["results"][k]["outcomes"]["source_f1"]
            assert len(used)==fixed["tp"] and len(s)==sum(fixed["breakdown"].values())
            hits[k]=used
            extra[k]=dict(greedy_tp=len(used),maximum_match_tp=max_tp,emitted=len(s))
    a,b=hits["rd_position"],hits["focused_position"]
    return dict(independent_cell_count=counts,checked_neighborhoods=len(errors)//2,
                max_normalized_input_absolute_difference=float(max(errors)),source_cutoff=extra,
                both=len(a&b),rd_only=len(a-b),focused_only=len(b-a),neither=len(refs)-len(a|b))

def main(data):
    parent=data/"ossdd_source"
    with np.load(parent/"source.npz") as manifest:
        split=dict(zip(manifest["tile_ids"],manifest["split"]))
    hashes={}
    counts=Counter()
    for tile,fold in split.items():
        file=parent/"public_cache/Chip_VH"/("Chip_VH_"+tile+".tif")
        hashes.setdefault(fold,set()).add(hashlib.sha256(file.read_bytes()).digest())
        a=parent/"public_cache/Metadata_aabb"/("Metadata_aabb_"+tile+".txt")
        rows=[list(map(int,s.split())) for s in a.read_text().splitlines()[1:] if s.strip()]
        counts[fold]+=sum(0<=row[-1]<700 and 0<=row[-2]<700 for row in rows)
    assert not hashes["train"]&hashes["holdout"]
    source=read(HERE/"source.json")
    assert (counts["train"],counts["holdout"])==(source["train_centers"],source["holdout_centers"])
    results={day:audit_day(day,data/"ossdd_dense_detector"/day) for day in ("20200719","20200724")}
    dump(HERE/"verification.json",dict(source_centers=dict(counts),identical_vh_files_between_splits=0,dates=results))
    print(results)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    main(parser.parse_args().data)


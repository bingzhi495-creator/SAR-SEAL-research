"""Build two isolated offline reader packets. Answer key and per-row links stay in a separate private tree."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import secrets
import shutil
from PIL import Image

from select_cases import OUT,ADMIN,read,save

HEADER=["案例编号","判断","信心","可见性","判读依据或不确定原因"]
SECRETS=secrets.SystemRandom()


def build(target):
    raw=read(ADMIN/"rendered.json")
    inventory=read(OUT/"intake.json")
    cases=raw["cases"]; template=(OUT/"viewer.html").read_text(encoding="utf8")
    assert len(cases)==inventory["total_review_items"]
    private_key=ADMIN/"reader_crosswalk.json"
    if private_key.exists() or target.exists():
        raise FileExistsError("Use a new, unissued packet root. Existing reader material is preserved.")
    index={}; issued=set()
    roots=("reader_A","reader_B")
    for which in roots:
        order=list(range(len(cases))); SECRETS.shuffle(order)
        mapping={}
        for k in order:
            while True:
                token=secrets.token_hex(5).upper()
                if token not in issued:break
            issued.add(token); mapping[token]=k
        index[which]=mapping
    assert list(index[roots[0]].values())!=list(index[roots[1]].values())
    stage=target.with_name(target.name+".building")
    stage.mkdir(parents=True,exist_ok=False)
    for which,mapping in index.items():
        folder=stage/which
        images=folder/"images"
        images.mkdir(parents=True)
        for code,k in mapping.items():
            for pol in ("vv","vh"):
                shutil.copyfile(ADMIN/"panels"/f"{k:03}_{pol}.png",images/f"{code}_{pol}.png")
        html=template.replace("__ITEMS__",json.dumps(list(mapping))).replace("__PACK__",secrets.token_hex(16))
        (folder/"index.html").write_text(html,encoding="utf8")
        with (folder/"blank.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream); writer.writerow(HEADER)
            writer.writerows([[code,"","","",""] for code in mapping])
    evidence=verify(stage,index)
    # Store the internal crosswalk before making the anonymous-only tree available to readers.
    save(private_key,dict(folder=str(target.resolve()),packet_maps=index))
    stage.rename(target)
    save(OUT/"package_qa.json",evidence)
    print(evidence)


def verify(root,index):
    total=0; images=0
    visually_same={}
    for which,mapping in index.items():
        folder=root/which
        assert {x.name for x in folder.iterdir()}=={"index.html","blank.csv","images"}
        h=(folder/"index.html").read_text(encoding="utf8")
        for term in ("http://","https://","selected.json","private/","unmatched","control_ship","S1A_","S1B_","workpoint","threshold","20200719","__ITEMS__"):
            assert term not in h
        assert h.count("connect-src 'none'")==1
        with (folder/"blank.csv").open(encoding="utf-8-sig",newline="") as stream:
            rows=list(csv.reader(stream))
        assert rows[0]==HEADER and rows[1:]==[[x,"","","",""] for x in mapping]
        total+=len(mapping)
        for code,k in mapping.items():
            assert len(code)==10 and all(c in "0123456789ABCDEF" for c in code) and h.count(code)==1
            for pol in ("vv","vh"):
                f=folder/"images"/f"{code}_{pol}.png"
                with Image.open(f) as im:
                    im.load()
                    assert im.size==(256,256) and im.mode=="RGB" and not im.info
                digest=hashlib.sha256(f.read_bytes()).digest()
                if (k,pol) not in visually_same:visually_same[k,pol]=digest
                else:assert digest==visually_same[k,pol]
                images+=1
        assert len(tuple((folder/"images").iterdir()))==2*len(mapping)
    a,b=index.values()
    assert not (set(a)&set(b)) and set(a.values())==set(b.values())
    assert len(set(visually_same.values()))==len(visually_same)
    return dict(packets_verified=2,items_per_reader=len(a),total_blank_result_rows=total,
        reviewed_png_copies=images,unique_pixel_panels=len(visually_same),image_text_metadata_fields=0,
        same_underlying_cases_and_images=True,order_differs=True,shared_case_ids=0,external_resources=0,
        item_ids_or_key_published=False,expert_labels_received=0,
        release_allowlist=["PROTOCOL_ZH.md","README_ZH.md","intake.json","image_quality.json","package_qa.json",
            "select_cases.py","images.py","package.py","viewer.html","qa_viewer.mjs","browser_qa.json",".gitignore"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=Path,required=True)
    build(parser.parse_args().target.resolve())

"""Audit native in-bounds candidates and report only aggregate counts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from acquire_positive import REVISION


def audit(root, split, flag):
    rows = json.loads((root/f"{split}_admission.json").read_text())["accepted"]
    seen = set()
    centers = defaultdict(set)
    patch_count, obj_count, nominal, borderline = Counter(), Counter(), Counter(), Counter()
    by_scene = set()
    for row in rows:
        idx = row["id"]
        if idx in seen:
            raise ValueError("Repeated patch ID in manifest")
        options = list((root/split).glob(f"*-vh-*-VD_{idx}_rescaled.npy"))
        if len(options) != 1:
            raise ValueError("Expected exactly one native VH member for each admitted patch")
        arr = np.load(options[0],mmap_mode="r",allow_pickle=False)
        xml_bytes = (root / split / f"DB_OPENSAR_VD_{idx}.xml").read_bytes()
        if sha256(xml_bytes).hexdigest() != row["xml_sha256"] or sha256(options[0].read_bytes()).hexdigest() != row["rc_sha256"]:
            raise ValueError("Saved member differs from intake manifest")
        if np.dtype(arr.dtype) != np.complex64 or list(arr.shape) != row["shape"] or not np.isfinite(arr).all():
            raise ValueError("Invalid native complex array")
        xml = ET.fromstring(xml_bytes)
        scene = xml.findtext("SARData/SARProduct")
        if row["scene"] != scene:
            raise ValueError("Inconsistent acquisition identity")
        date = scene.split("_")[5][:8]
        if date not in options[0].name:
            raise ValueError("Native member date disagrees with XML")
        seen.add(idx)
        by_scene.add(scene)
        valid = 0
        for ship in xml.findall(".//List_of_ships/Ship"):
            if ship.findtext("Is_Vessel","").strip().lower() != flag or ship.findtext("Confidence","").strip().upper() != "HIGH":
                continue
            box = ship.find("BoundingBox_RC_Local")
            if box is None:
                continue
            top,left,bottom,right = (int(box.findtext(k)) for k in ("Top","Left","Bottom","Right"))
            nominal[scene]+=1
            if 0<=top<bottom<=arr.shape[0] and 0<=left<right<=arr.shape[1]:
                valid+=1
                centers[scene].add((ship.findtext("Centroid_Position/SARData_Line"),ship.findtext("Centroid_Position/SARData_Sample")))
                if max(bottom-arr.shape[0],right-arr.shape[1]) == 0:
                    borderline[scene]+=1
        if not valid:
            raise ValueError("Manifest accepted without an in-bounds candidate")
        patch_count[scene] += 1
        obj_count[scene] += valid
    per_scene = [{"acquisition":scene,"patches":patch_count[scene],"in_bounds_objects":obj_count[scene],
                  "distinct_absolute_centroids":len(centers[scene]),"touching_right_or_bottom_exclusive_limit":borderline[scene]}
                 for scene in sorted(by_scene)]
    return {"patches":len(seen),"in_bounds_objects":sum(obj_count.values()),"distinct_absolute_centroids":sum(map(len,centers.values())),
            "within_accepted_patches_out_of_bounds":sum(nominal.values())-sum(obj_count.values()),"groups":per_scene}, seen


def verify_split_coverage(root):
    coverage = {}
    assigned = set()
    for split in ("train", "val", "test"):
        label_path = root / "full_labels" / split / "patch_to_acquisition.json"
        mapping = json.loads(label_path.read_text())
        scenes = set(mapping["id_to_sar_product"].values())
        if mapping["publication_revision"] != REVISION or scenes & assigned:
            raise ValueError("Wrong revision or shared acquisition across publisher splits")
        assigned.update(scenes)
        input_root = root / "full_training" if split == "train" else root
        manifest = json.loads((input_root / "publisher_nonship" / f"{split}_admission.json").read_text())
        n = len(mapping["id_to_sar_product"])
        if (manifest["available_prefix"] != manifest["total_bytes"]
                or n != manifest["unique_vh_ids_encountered"] or n != manifest["vh_headers_encountered"]):
            raise ValueError("Full VH coverage and XML count do not agree")
        coverage[split] = {"acquisitions": len(scenes), "distinct_native_vh_patch_ids": n,
                           "published_xml_members": n}
    return coverage


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--include-full-training",action="store_true")
    args=cli.parse_args()
    roles = [("train_pilot",args.root,"train"),("validation",args.root,"val"),("test",args.root,"test")]
    if args.include_full_training:
        roles.append(("train_full",args.root/"full_training","train"))
    result = {"revision":REVISION,"polarization":"VH","bounding_box_convention":"native author top,left,bottom,right; admissible 0 <= low < high <= array extent", "roles":{}}
    if args.include_full_training:
        result["source_coverage"] = verify_split_coverage(args.root)
    for role, source, split in roles:
        pos,pids=audit(source,split,"true")
        neg,nids=audit(source/"publisher_nonship",split,"false")
        result["roles"][role]={"positive":pos,"publisher_nonship":neg,"patches_with_both":len(pids&nids),"unique_annotated_patches":len(pids|nids)}
        print(role,"patches/objects",pos["patches"],pos["in_bounds_objects"],neg["patches"],neg["in_bounds_objects"],flush=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

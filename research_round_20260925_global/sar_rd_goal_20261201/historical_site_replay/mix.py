"""Pool disjoint reference-composition strata after freezing one public chip classifier."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARMS={"image_only":"image_only_ship","history_only":"footprint_only_ship","image_and_history":"image_and_footprint_ship"}
DAYS=("20200724","20200824","20200910")


def read(path):
    return json.loads(path.read_bytes())


def group(empty, multi):
    out={}
    for arm, k in ARMS.items():
        positive,negative=empty["ship"],empty["nonship"]
        n1,n0=positive["chips"],negative["chips"]
        tp,fp=positive[k],negative[k]
        m=multi["all"]["all"]["arms"][arm]
        n1+=m["positive_bags"];n0+=m["negative_bags"]
        tp+=m["tp"];fp+=m["fp"]
        out[arm]=dict(known_positive_chips=n1,known_nonship_only_chips=n0,
            true_ship_chips_called=tp,known_nonship_only_chips_called=fp,
            known_chip_precision=tp/(tp+fp) if tp+fp else None,known_chip_recall=tp/n1 if n1 else None)
    return out


def run():
    empty=read(HERE.parent/"native_rd_empty_chips/results.json")
    bags=read(HERE.parent/"native_rd_multiref_transfer/results.json")
    assert empty["fixed_cut"]==bags["cutoff"]
    output={}
    for d in (*DAYS,"all"):
        m=bags["results"]["pooled" if d=="all" else d]
        g=empty["all"] if d=="all" else empty["dates"][d]
        rows=group(empty["single_reference_replay"][d],m)
        for arm,record in rows.items():
            strata={}
            for name in ("all_sea_with_represented_swath","all_sea_both"):
                z=g["groups"][name]
                weak=z[ARMS[arm]]
                calls=record["true_ship_chips_called"]+record["known_nonship_only_chips_called"]+weak
                strata[name]=dict(reference_empty_chips=z["chips"],reference_empty_chips_called=weak,
                    fraction_of_calls_with_a_known_ship=record["true_ship_chips_called"]/calls if calls else None)
            record["when_including_reference_empty"]=strata
        output[d]=rows
    for arm in ARMS:
        allrow=output["all"][arm]
        for field in ("known_positive_chips","known_nonship_only_chips","true_ship_chips_called","known_nonship_only_chips_called"):
            assert allrow[field]==sum(output[d][arm][field] for d in DAYS)
        for s,total in allrow["when_including_reference_empty"].items():
            assert total["reference_empty_chips_called"]==sum(output[d][arm]["when_including_reference_empty"][s]["reference_empty_chips_called"] for d in DAYS)
    (HERE/"mix.json").write_text(json.dumps(dict(unit="chip-level known-vessel presence",frozen_cut=empty["fixed_cut"],
        empty_rows_are_not_confirmed_false_alarms=True,scopes=output),indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run()

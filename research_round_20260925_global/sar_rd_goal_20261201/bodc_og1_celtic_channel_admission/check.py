"""Read bounded public BODC OG1 index and metadata for two fixed radar days."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

BASE = "https://linkedsystems.uk/erddap/"
FILES = BASE + "files/Public_OG1_Data_001/"
DATES = {"82C1": ("2020-12-03T18:06:16Z", "2020-12-03T18:06:48Z"),
         "CAB1": ("2020-12-27T06:06:40Z", "2020-12-27T06:07:13Z")}
RECEIPTS = []


def utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def csv_subset(url, limit):
    with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=15) as r:
        content = r.read(limit+1)
        status = r.status
    if status != 200 or len(content) > limit:
        raise ValueError("Incomplete public OG1 CSV")
    RECEIPTS.append(dict(url=url, status=status, bytes=len(content), sha256=sha256(content).hexdigest()))
    return list(csv.DictReader(StringIO(content.decode("utf-8"))))


def inventory():
    rows = csv_subset(FILES+".csv", 12_000)
    folders = {row["Name"]: re.fullmatch(r".+_(\d{8})/", row["Name"]) for row in rows}
    if len(folders) != len(rows) or any(m is None for m in folders.values()):
        raise ValueError("OG1 root contains unexpected or duplicate directory names")
    selected = [folder for folder, match in folders.items() if match[1] <= "20201227"]
    products = []
    for folder in selected:
        members = csv_subset(FILES+folder+".csv", 8_000)
        names = [member["Name"].removesuffix(".nc") for member in members if member["Name"].endswith(".nc")]
        if not names or len(names) > 2:
            raise ValueError("Unexpected number of public glider data members")
        for name in names:
            rows = csv_subset(BASE+f"info/{name}/index.csv", 60_000)
            global_fields = {row["Attribute Name"]:row["Value"] for row in rows
                             if row["Variable Name"] == "NC_GLOBAL" and row["Row Type"] == "attribute"}
            first, last = [global_fields[k] for k in ("time_coverage_start", "time_coverage_end")]
            near = {k: utc(a)-timedelta(days=1) <= utc(last) and utc(first) <= utc(b)+timedelta(days=1)
                    for k, (a,b) in DATES.items()}
            exact = {k: utc(a) <= utc(last) and utc(first) <= utc(b) for k, (a,b) in DATES.items()}
            products.append(dict(folder=folder, metadata_member=name, start=first,
                                 end=last, native_parent_temporal_overlap=exact, within_one_day=near))
    return dict(folders=len(folders), deployment_date_candidates=len(selected), products=products,
                total_bytes=sum(r["bytes"] for r in RECEIPTS), receipts=RECEIPTS,
                native_SAR_windows=DATES, dataset="Public_OG1_Data_001 only", scored_RD=False)


if __name__ == "__main__":
    out = inventory()
    output = Path(__file__).with_name("receipt.json")
    output.write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print(out['folders'], out['deployment_date_candidates'], out['total_bytes'])
    print(out['products'])

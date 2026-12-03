"""Read publisher chunk listings for the nominal Baltic coverage plan."""
import json

from coverage import HERE, LISTING, PRODUCT, Reader


def run():
    reader = Reader()
    selected = json.loads((HERE / "range_support.json").read_bytes())["area_only_nominal_polish_selection"]
    groups = []
    for group in [row["group"] for row in selected]:
        endpoint = f"{LISTING}{PRODUCT}/burst_{group}/echo/c?recursive=true&limit=200"
        items = reader.json(endpoint, 128000)
        by_file = {item["path"]: int(item["size"]) for item in items if item["type"] == "file"}
        if len(by_file) != 128:
            raise ValueError(f"Expected a complete listing of 128 chunks for group {group}")
        groups.append({"group": group, "storage_chunks": len(by_file),
                       "entire_group_compressed_bytes": sum(by_file.values())})
    return {"groups": groups, "total_compressed_echo_bytes": sum(x["entire_group_compressed_bytes"] for x in groups),
            "inventory_metadata_received_bytes": reader.used, "science_bytes_downloaded": 0}


if __name__ == "__main__":
    result = run()
    (HERE / "planned_echo_budget.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf8")

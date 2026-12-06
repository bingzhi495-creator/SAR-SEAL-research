"""Read the two bounded non-vessel aircraft GPS logs for the unresolved camera dates."""
from datetime import datetime
import json
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from probe import nmea_clock, second_gap


ROOT = Path(__file__).resolve().parent
DAYS = ("2023-10-18", "2024-06-21")


def run(previous):
    outputs = []
    for day in DAYS:
        item, = [event for event in previous["results"] if event["day"] == day]
        sample, = item["gnss_utc_endpoints"]
        initial = sample["evidence"][0]
        site, path = unquote(urlsplit(initial["url"]).path.lstrip("/")).split("/", 1)
        if PurePosixPath(path).name != "GPS-Log.log":
            raise ValueError("Expected public aircraft GNSS metadata")
        total = int(initial["content_range"].split("/")[-1])
        if total > 6_000_000:
            raise ValueError("Exceeded bounded public aircraft logger size")
        result = nmea_clock(site, path, total, day, window=3_000_000)
        if not result["full_logger_bytes_read"] or not result["all_rows_in_time_order"]:
            raise ValueError("Could not reconcile complete logged aircraft time bounds")
        lower, upper = (datetime.fromisoformat(result[value]) for value in ("first_utc", "last_utc"))
        distances = {}
        for scene in item["sar"]:
            start, stop = (datetime.fromisoformat(scene[key]) for key in ("utc_start", "utc_stop"))
            distances[scene["name"]] = second_gap(start, stop, lower, upper)
        result.update(day=day, gap_to_recovered_utc_records_s=distances)
        outputs.append(result)
    return outputs


if __name__ == "__main__":
    previous = json.loads((ROOT / "receipt.json").read_text(encoding="utf-8"))
    results = run(previous)
    (ROOT / "utc_review.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in results:
        print(item["day"], item["accepted_utc_rows"], item["first_utc"], item["last_utc"],
              min(item["gap_to_recovered_utc_records_s"].values()))

"""Public civil identity and date checks. Never persist raw tracks or identifiers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "baltic_nonais_log_frontier" / "probe.py"
HELPERS = runpy.run_path(str(PREVIOUS))
DATE = ("2024-12-18T00:00:00Z", "2024-12-18T23:59:59Z")
GATE = ("2024-12-18T16:25:40Z", "2024-12-18T16:31:40Z")
DATASETS = "https://api.dane.gov.pl/1.4/datasets/"


def port_resources(key):
    endpoint = DATASETS + key + "/resources"
    body, receipt = HELPERS["fetch"](endpoint, 250_000, params={"page_size": 100})
    result = json.loads(body)
    rows = [item["attributes"] for item in result["data"]]
    dates = sorted({item["data_date"] for item in rows if item.get("data_date")})
    return receipt | {
        "total_published_resources": result["meta"]["count"],
        "page_complete": not bool(result["links"].get("next")),
        "resources_on_page": len(rows),
        "earliest_data_date_on_page": dates[0] if dates else None,
        "latest_data_date_on_page": dates[-1] if dates else None,
        "resource_data_date_2024_on_page": sum(date.startswith("2024-") for date in dates),
        "resource_titles": [item["title"] for item in rows],
    }


def ais_control(key, dates):
    value = HELPERS["source_ais"](key, dates)
    value.pop("sha256")
    return value


def main():
    jobs = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, key in {"svanen": "308851000", "khatanga": "273441760"}.items():
            for desc, dates in {"day": DATE, "six_minutes": GATE}.items():
                jobs[f"{name}_{desc}"] = pool.submit(ais_control, key, dates)
        for name, key in {"port_live": "762", "port_history": "1468"}.items():
            jobs[name] = pool.submit(port_resources, key)
        report = {}
        for name, job in jobs.items():
            try:
                report[name] = job.result()
            except Exception as exc:
                response = getattr(exc, "response", None)
                report[name] = {"status": "unavailable", "error_type": type(exc).__name__,
                                "http_status": None if response is None else response.status_code}
    report["empty_route_is_not_evidence_of_absence"] = True
    report["raw_tracks_retained"] = False
    body = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (HERE / "archive_receipt.json").write_text(body, encoding="utf-8", newline="\n")
    print(body)


if __name__ == "__main__":
    main()

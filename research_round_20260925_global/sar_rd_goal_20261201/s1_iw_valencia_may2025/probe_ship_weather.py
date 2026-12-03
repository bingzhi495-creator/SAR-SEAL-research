"""Check Météo-France vessel-observation support near the two catalog passes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json

import requests

HERE = Path(__file__).resolve().parent
URL = "https://tabular-api.data.gouv.fr/api/resources/4a7a4fbf-b465-4248-b489-102e45810a19/data/"
PERIODS = {
    "Valencia": ("2025-05-05T17:58:00Z", "2025-05-05T18:06:00Z", (-3.28, 38.53, .017, 40.76)),
    "Labrador": ("2025-03-15T21:45:00Z", "2025-03-15T21:53:00Z", (-62.49, 51.20, -58.32, 53.46)),
}


def time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def query(first, last, extent=None):
    params = dict(page_size=1, columns="validity_time,lon,lat")
    if first is not None:
        params.update(validity_time__greater=first, validity_time__less=last)
    if extent is not None:
        x0, y0, x1, y1 = extent
        params.update(lon__greater=x0, lon__less=x1, lat__greater=y0, lat__less=y1)
    with requests.Session() as client:
        client.trust_env = False
        with client.get(URL, params=params, timeout=(7, 13), stream=True) as response:
            response.raise_for_status()
            raw = response.raw.read(16001, decode_content=True)
            assert len(raw) <= 16000
            status = response.status_code
    result = json.loads(raw)
    count = result["meta"]["total"]
    assert len(result["data"]) == min(1, count)
    if count and first is not None:
        assert first is not None and time(first) <= time(result["data"][0]["validity_time"]) <= time(last)
    return dict(rows=count, status=status, sha256=sha256(raw).hexdigest(), body_bytes=len(raw))


def run():
    jobs = {"whole_2025": (None, None, None)}
    for case, (first, last, extent) in PERIODS.items():
        jobs[case + "_envelope"] = (first, last, extent)
        jobs[case + "_global_time_control"] = (first, last, None)
    with ThreadPoolExecutor(5) as pool:
        futures = {key: pool.submit(query, *filter_args) for key, filter_args in jobs.items()}
        record = {key: future.result() for key, future in futures.items()}
    assert all(record[key + "_envelope"]["rows"] <= record[key + "_global_time_control"]["rows"]
               for key in PERIODS)
    report = dict(requests=record, periods=PERIODS, source=URL, stored_individual_rows=0,
                  scope="Weather observations from participating ships, not AIS or port departure evidence")
    with (HERE / "ship_weather_receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    run()


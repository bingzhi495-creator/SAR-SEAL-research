"""Anonymous bounded NPA schedule-page date and table coverage receipt."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import requests

HERE = Path(__file__).resolve().parent
SOURCE = "https://shippos.nigerianports.gov.ng/"
CAP = 2_000_000
DATES = ("2020-08-24", "2020-09-10")
FORMATS = ("%B %d, %Y", "%d/%m/%y", "%d/%m/%Y")


class TableDates(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.depth, self.form_controls = 0, 0, 0
        self.dates = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables += 1
            self.depth += 1
        if tag in {"input", "select", "form"}:
            self.form_controls += 1

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            return
        for raw in re.findall(r"(?:[A-Z][a-z]+ \d{1,2}, \d{4}|\d{2}/\d{2}/(?:20)?\d{2})", data):
            for fmt in FORMATS:
                try:
                    value = datetime.strptime(raw, fmt)
                except ValueError:
                    continue
                self.dates.append(value.date().isoformat())
                break


def main():
    with requests.get(SOURCE, timeout=(8, 20), stream=True) as response:
        response.raise_for_status()
        page = response.raw.read(CAP + 1, decode_content=True)
        status = response.status_code
    if not 0 < len(page) <= CAP:
        raise ValueError("Anonymous schedule exceeds bounded HTML read")
    parser = TableDates()
    parser.feed(page.decode("utf-8", "replace"))
    if not parser.tables or not parser.dates:
        raise ValueError("Public schedule table is empty or not parsed")
    receipt = dict(source=SOURCE, status=status, observed_utc=datetime.now(timezone.utc).isoformat(),
                   decoded_anon_html_bytes=len(page), data_tables=parser.tables, date_tokens=len(parser.dates),
                   date_tokens_by_calendar_year=dict(sorted(Counter(x[:4] for x in parser.dates).items())),
                   earliest_visible_table_date=min(parser.dates), date_tokens_at_needed_dates={
                       d: parser.dates.count(d) for d in DATES}, html_form_input_select_elements=parser.form_controls,
                   html_sha256=sha256(page).hexdigest(), raw_records_retained=False)
    (HERE / "port_snapshot.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

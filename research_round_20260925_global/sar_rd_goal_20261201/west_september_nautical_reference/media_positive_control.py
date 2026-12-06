"""Probe two September government media indices and publish aggregate counts only."""

from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
import json
import re
import subprocess

HERE = Path(__file__).resolve().parent
INDEX = 'https://nigerianports.gov.ng/wp-json/wp/v2/media'
PHRASES = re.compile(r'(?i)shipping[ -]position|ships?[ -](?:expected|in ports?)|ship movement|vessel schedule|ship journal|port call')


def check(year):
    query = urlencode({'after': f'{year}-09-01T00:00:00', 'before': f'{year}-09-30T23:59:59',
                       'per_page': 100, 'media_type': 'application', '_fields': 'date,source_url,title'})
    url = f'{INDEX}?{query}'
    output = subprocess.run(['curl.exe', '-fsSL', '--max-time', '12', '--max-filesize', '110000', url],
                            capture_output=True, check=True).stdout
    entries = json.loads(output)
    assert len(entries) < 100
    titles = [x['title']['rendered'] for x in entries]
    return dict(url=url, bytes=len(output), sha256=sha256(output).hexdigest(), documents=len(entries),
                title_ship_schedule_or_log=sum(bool(PHRASES.search(t)) for t in titles))


if __name__ == '__main__':
    result = {str(year): check(year) for year in (2019, 2020)}
    assert result['2019']['title_ship_schedule_or_log'] > 0
    (HERE / 'media_verification.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf8')

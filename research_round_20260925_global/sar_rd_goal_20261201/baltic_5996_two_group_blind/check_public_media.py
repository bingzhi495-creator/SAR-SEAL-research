"""Check whether three operator-published JPEG headers can validate same-pass activity."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import requests

HERE = Path(__file__).resolve().parent
LIMIT = 65536
FILES = (
    "https://balticpower.pl/media/1522/turbine-installed.jpg",
    "https://balticpower.pl/media/1519/turbine-installated-2.jpg",
    "https://www.orlen.pl/en/about-the-company/media/press-releases/current/2025/july-2025/orlen-commences-installation-of-europes-largest-offshore-wind-turbines-first-polish-offshore-turbine-now-in-place/_jcr_content/root/articlecontainer/articlecontentcontainer/image.coreimg.jpeg/1751984832014/blp3.jpeg",
)


def header(url):
    with requests.get(url,headers={"Range":f"bytes=0-{LIMIT-1}","Accept-Encoding":"identity"},
                      auth=lambda r:r,stream=True,allow_redirects=False,timeout=(8,14)) as r:
        status,span,length = r.status_code,r.headers.get("Content-Range"),r.headers.get("Content-Length")
        body = r.raw.read(LIMIT) if status in (200,206) else b""
    details = dict(exif_image_measurement_tags_observed=False,clock_tag_present=None,
                   UTC_offset_tag_present=None,gps_time_and_position_tags_present=None,parsed_exif_capture_date=None)
    if body.startswith(b"\xff\xd8"):
        with Image.open(BytesIO(body)) as img:
            data = img.getexif()
            device = data.get_ifd(34665)
            gps = data.get_ifd(34853)
            clock = device.get(36867)
            date = None if not clock else datetime.strptime(clock,"%Y:%m:%d %H:%M:%S").date().isoformat()
            details = dict(exif_image_measurement_tags_observed=bool(data),clock_tag_present=36867 in device,
                           UTC_offset_tag_present=36881 in device,
                           gps_time_and_position_tags_present=all(x in gps for x in (1,2,3,4,7,29)),
                           parsed_exif_capture_date=date)
    return dict(source=url,HTTP=status,prefix_bytes=len(body),body_prefix_sha256=sha256(body).hexdigest(),
                response_content_range=span,response_declared_length=length,**details)


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(header,FILES))
    with (HERE/"operator_media_headers.json").open("w",encoding="utf-8") as out:
        json.dump({"prefix_limit_bytes_per_item":LIMIT,"receipt":result,"photo_data_saved":False,
                   "actual_per_ship_or_per_frame_coordinates_saved":False},out,indent=2,sort_keys=True)
        out.write("\n")
    print([(x["HTTP"],x["prefix_bytes"],x["parsed_exif_capture_date"],x["gps_time_and_position_tags_present"]) for x in result],flush=True)


if __name__ == "__main__":
    main()

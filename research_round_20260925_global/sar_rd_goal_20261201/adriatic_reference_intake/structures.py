"""Date-qualified area and facility counts, with no facility coordinates or identifiers written."""
from collections import Counter
from io import BytesIO
import re
import unicodedata
from zipfile import ZipFile

import fitz
import openpyxl
import requests
from shapely.geometry import Point,shape

from admit import HERE,PRODUCT,load_scopes,save,screen
import shapefile

PRE="https://unmig.mase.gov.it/wp-content/uploads/2018/08/piattaforme.xlsx"
POST="https://www.mase.gov.it/portale/documents/d/guest/all_1_relazione_al_parlamento_2022-doc-pdf"
EM="https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/ddbe3597-4e3f-4e74-8d31-947c4efef2e9/attachments/EMODnet_HA_OG_Offshore_Installations_20240216.zip"


def bounded(url,limit):
    with requests.get(url,stream=True,timeout=35,auth=lambda req:req) as q:
        q.raise_for_status()
        assert int(q.headers.get("Content-Length",0))<=limit
        buf=BytesIO()
        for chunk in q.iter_content(65536):
            buf.write(chunk)
            assert buf.tell()<=limit
    return buf.getvalue()


def norm(x):
    return re.sub(r"[^a-zA-Z0-9]","",unicodedata.normalize("NFKD",str(x or ""))).lower()


def old_registry():
    w=openpyxl.load_workbook(BytesIO(bounded(PRE,200000)),read_only=True,data_only=True)
    it=iter(w.active.values)
    date=str(next(it)[0])
    assert "30 giugno 2020" in date and "19 ottobre 2020" in date
    head=next(it)
    assert "Status"==head[21] and "Altezza SLM" in head[13]
    records={}
    for r in it:
        if not isinstance(r[0],(float,int)) or not isinstance(r[8],(float,int)):
            continue
        name=norm(r[2])
        assert name not in records
        note=norm(" ".join(str(r[i] or "") for i in (18,20,21)))
        height=r[13] if isinstance(r[13],(float,int)) else None
        year=r[11] if isinstance(r[11],(float,int)) else None
        standing=height is not None and height>0 and year is not None and year<=2020
        excluded=any(s in note for s in ("sottomarin","galleggiant","nave","dismess","inattiv","nonoperativ"))
        role=any(norm(r[i])=="si" for i in (23,24,25))
        records[name]=(Point(float(r[9]),float(r[8])),standing and not excluded,role)
    return records


def year_end():
    blob=bounded(POST,4500000)
    doc=fitz.open(stream=blob,filetype="pdf")
    assert "31 dicembre 2022" in " ".join(doc[17].get_text().split())
    out={}
    for i in range(18,26):
        for table in doc[i].find_tables().tables:
            if table.col_count!=9:continue
            for row in table.extract():
                num,name,kind,detail,yr,_,_,lon,lat=row
                if not str(num).strip().isdigit():continue
                if not str(yr).strip().isdigit():continue
                try:pt=Point(float(lon.replace(",",".")),float(lat.replace(",",".")))
                except (ValueError,AttributeError):continue
                assert int(num) not in out
                out[int(num)]=dict(key=norm(name),kind=norm(kind),detail=norm(detail),year=int(yr),pt=pt)
    assert len(out)>110
    return list(out.values())


def main():
    _,_,pairs,areas,_=load_scopes()
    before=old_registry()
    post=year_end()
    name_year=[]
    for rec in post:
        if rec["key"] in before:
            pt,above,role=before[rec["key"]]
            here=screen.project(pt.x,pt.y)
            there=screen.project(rec["pt"].x,rec["pt"].y)
            if (here[0]-there[0])**2+(here[1]-there[1])**2<=100**2 and above and rec["year"]<=2020:
                if rec["kind"] in ("fmi","nui") and rec["detail"] in ("","stcr","scr"):
                    name_year.append((rec["pt"],role))
    with ZipFile(BytesIO(bounded(EM,500000))) as zipf:
        base=next(name[:-4] for name in zipf.namelist() if name.lower().endswith(".shp"))
        reader=shapefile.Reader(**{ext:BytesIO(zipf.read(base+"."+ext)) for ext in ("shp","shx","dbf")},encoding="latin-1")
        em=[(shape(f.shape.__geo_interface__),f.record.as_dict()) for f in reader.iterShapeRecords()]
    source_total=len(em)
    inside=[at for pt,at in em if areas["parent"].covers(pt)]
    def scope(geo):
        selected=[(p,role) for p,role in name_year if geo.covers(p)]
        return dict(fixed_crossdated_2020_above_and_2022_fixed=len(selected),
                    explicit_2020_support_transit_or_compression=sum(role for _,role in selected),
                    distinct_charted_locations=len(set(p.wkb for p,_ in selected)))
    counts={name:scope(poly) for name,poly in areas.items()}
    within=[p for p,role in name_year if role and areas["burst_water"].covers(p)]
    near=[p for p,role in name_year if areas["burst_water"].covers(p)]
    groups=sum(any(b[1][6].covers(p) for p in near) for b in pairs)
    initial_roles=sum(any(b[1][6].covers(p) for p in within) for b in pairs)
    save(HERE/"structures.json",dict(raw_product=PRODUCT,raw_parent_emodnet_rows=len(inside),
        emodnet_total_rows=source_total,raw_parent_emodnet_country_counts=dict(Counter(r["COUNTRY"] for r in inside)),
        emodnet_not_an_independent_confirmation_of_italian_ministry_positions=True,
        italian_2020_registry_rows=len(before),official_2022_december_rows_parsed=len(post),
        complete_source_counts_2022_kind=dict(Counter(r["kind"] for r in post)),
        fixed_surface_records_with_matching_dates_positions_all_italy=len(name_year),qualified_by_scope=counts,
        matched_bursts_with_crossdated_fixed_surface_records=groups,
        matched_bursts_with_explicit_pre2022_role_sites=initial_roles,
        registry_sites_do_not_label_individual_native_pixels=True,
        sources={"italian_official_2020":PRE,"italian_2022_offshore_safety_committee":POST,"emodnet":EM}))


if __name__=="__main__":
    main()

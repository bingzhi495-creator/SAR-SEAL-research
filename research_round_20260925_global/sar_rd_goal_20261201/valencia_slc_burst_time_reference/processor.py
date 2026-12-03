"""Verify the exact production bistatic setting and the same-take ETAD metadata."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path

import probe as time_check

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def reuse(label, folder):
    code=ROOT/folder/"probe.py"
    spec=importlib.util.spec_from_file_location(label,code)
    app=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app

beam=reuse("beam_support","valencia_electronic_beam")
attitude=reuse("grd_attitude","valencia_downlink_attitude")
PP1="S1C_AUX_PP1_V20250224T000000_G20250220T125150"
MPC="https://sar-mpc.eu/api/v1/"
ODATA="https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
ETAD_FILTER=("startswith(Name,'S1C_IW_ETA') and contains(Name,'004AB4') and "
            "ContentDate/Start le 2025-05-05T18:01:53.279Z and ContentDate/End ge 2025-05-05T18:01:53.356Z")
GRD_FIELDS=("bistaticDelayCorrectionApplied","applicationLutId","topsFilterConvention")
OPTIONS=("correctBistaticDelayFlag","correctBistaticDelayMethod")
PROD_IW=("IW_SL1__1","IW_SL2__1","IW_SLC__1","IW_GRDH_1")

def processor_config(grd_job):
    catalog, query=time_check.body(MPC,{"product_type":"AUX_PP1","product_name":PP1,
                        "mode":"extended","page_size":5},15000)
    r,=catalog["results"]
    prior=time_check.saved("valencia_electronic_beam","beams.json") if hasattr(time_check,"saved") else json.loads(
           (ROOT/"valencia_electronic_beam"/"beams.json").read_bytes())
    if (prior["production_manifest"]["resource_basenames"]["AUX_PP1"]!=PP1 or r["product_name"]!=PP1
            or r["sentinel1"]["mission"]!="S1C" or r["sentinel1"]["instr_conf_id"]!=5):
        raise ValueError("The processor archive is not the same production input")
    beam.SOURCES["AUX_PP1"]=(PP1,r["uuid"],r["size"],r["hash"].removeprefix("md5:"))
    root, archive=beam.exact_aux("AUX_PP1")
    votes={}
    all_options=[]
    for p in root.findall("productList/product"):
        proc=p.find("commonProcParams")
        controls={id:proc.findtext(id) for id in OPTIONS}
        all_options.append(tuple(controls.values()))
        name=p.findtext("productId")
        if name in PROD_IW:
            votes[name]=controls
    if set(votes)!=set(PROD_IW) or set(all_options)!={("true","Coarse")}:
        raise ValueError("Exact operational IW bistatic metadata inconsistent with prior check")
    g,etag=grd_job.result()
    node=attitude.element(g,b"processingInformation")
    fields={k:node.findtext(k) for k in GRD_FIELDS}
    defaults={n.findtext("applicationLutId") for n in root.findall("applicationLutList/applicationLut")}
    if fields["bistaticDelayCorrectionApplied"]!="true" or fields["applicationLutId"] not in defaults:
        raise ValueError("Application LUT or bistatic flag not confirmed against GRD")
    timing_tags=sorted({n.tag for n in root.iter() if any(
        t in n.tag.lower() for t in ("bistatic","latch","instrumenttiming","timing"))})
    return dict(MPC_catalog=query,PP1_exact_archive=archive,
                actual_grd_prefix_bytes=len(g),actual_grd_etag=etag,product_grd_switch_fields=fields,
                production_IW_product_specific_switches=votes,
                counted_product_rows=len(all_options),matched_application_LUT=fields["applicationLutId"],
                PP1_names_relevant_to_correction=timing_tags,
                separately_verifiable_latch_correction_enabled=None)

def etad():
    result, receipt=time_check.body(ODATA,{"$filter":ETAD_FILTER,
                        "$select":"Id,Name,ContentDate,S3Path,ContentLength","$top":10},15000)
    record,=result["value"]
    slug=record["Name"].removesuffix(".SAFE")
    stac=f"https://stac.dataspace.copernicus.eu/v1/collections/sentinel-1-etad/items/{slug}"
    data, meta=time_check.body(stac,{},25000)
    names=("annotation_schema","annotation_orbit","safe_manifest","measurement")
    urls={k:data["assets"][k]["href"] for k in names}
    root=f"https://download.dataspace.copernicus.eu/odata/v1/Products({record['Id']})/Nodes({record['Name']})"
    path=urls["annotation_schema"].split("/")[-1]
    check=time_check.access_status(root+f"/Nodes(annotation)/Nodes({path})/$value","GET")
    return dict(ETAD_Catalog=receipt,product=record,ETAD_STAC=meta,
                listed_asset_paths=urls,ETAD_xml_access=check,ETAD_corrections_read=False)

def run():
    with ThreadPoolExecutor(3) as work:
        g=work.submit(attitude.exact_prefix)
        p=work.submit(processor_config,g)
        e=work.submit(etad)
        result=dict(state="actual_production_PP1_and_same_scene_ETAD_catalogue_verified",
                    processor=p.result(),ETAD=e.result(),native_waveform_bytes=0,ais_read=False,
                    actual_local_alignment_or_scored_area=None)
    (HERE/"processor_and_etad.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    print(result["state"],result["processor"]["product_grd_switch_fields"],result["ETAD"]["ETAD_xml_access"],flush=True)

if __name__=="__main__":
    run()

"""Check direct catalog and fresh official geography receipts from the dated screening."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
body=(HERE/"receipt.json").read_bytes()
out=json.loads(body)


def check(predicate,reason):
    if not predicate:
        raise ValueError(reason)


check(out["protocol_sha256"]==sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),"Protocol checksum differs")
check(out["implementation_sha256"]==sha256((HERE/"screen.py").read_bytes()).hexdigest(),"Source checksum differs")
live=out["primary_public_inventory"]
check(live["http"]==200 and live["root_entries"]==148 and live["unique_public_zarr_products"]==145 and
      not live["pagination_link_present"],"RFInject response completeness differs")
check(out["products_2024_or_later"]==sum(out["date_counts"].values())==
      sum(out["catalogue_source_count"].values())==56,"Date screen population differs")
check(out["northern_prefilter"]=={"in_broad_north":14,"has_sea_in_broad_north":10},"Sea screen population differs")
known,=out["products_with_norwegian_covered_sea"]
check(known["bucket_parent"]==out["existing_registered_overlap_excluded"] and known["already_measured"] and
      known["nominal_official_main_sea_km2"]==1880.06327,"Registered Norwegian product differs")
nearest=out["outside_closest"][:3]
check([r["approx_distance_to_covered_sea_km"] for r in nearest]==[53.3927,146.0835,287.3763] and
      all(not x["all_positive_zone_km2"] for x in nearest),"Nearby exclusions differ")
fresh=out["publication_ready_intersection_geometries_rechecked"]
check(set(fresh)=={r["bucket_parent"] for r in [known,*nearest]},"Fresh geographic corroboration rows differ")
check(all(x["http"]==200 and x["verified_same_geographic_polygon"] and len(x["same_product_directory_identifiers"])==2
          for x in fresh.values()),"Live NASA ASF official footprints differ")
check(not out["new_public_AIS_queries"] and out["count_new_tracks_ge4"]==0 and
      not out["new_RFInject_waveforms_requested"] and out["unknown_population_denominator"],"Scope differs")
print(json.dumps({"receipt_sha256":sha256(body).hexdigest(),"live_public_directory_bytes":live["body_bytes"],
                  "official_catalogue_metadata_bytes":sum(v["body_bytes"] for v in fresh.values())}))

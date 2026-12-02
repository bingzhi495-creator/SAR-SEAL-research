"""Check public table identities and independent frozen-network forward algebra."""
import hashlib
import json
import numpy as np
from scipy.special import expit
from evaluate import HERE, SOURCE, FIELDS, BRANCHES, SEEDS, read, trained, relative, scores


def main():
    results=read(HERE/"results.json")
    assert results["original_local_contrast_and_registry_receipts_match"]
    assert results["known_centers"]==17
    models,thresholds=trained()
    rng=np.random.default_rng(2206)
    reference=np.exp(rng.normal(0,3,(400,3,3)))
    refdb=10*np.log10(reference)
    mid=np.sort(refdb.reshape(-1,9),axis=1)[:,4]
    norm=np.maximum(-12,np.minimum(12,refdb-mid[:,None,None])).astype("f8")/12
    assert np.max(abs(norm-relative(reference)))<8e-8
    gaps=[]
    for arm in BRANCHES:
        for net in models[arm]:
            w,b,v,c=[p.detach().numpy() for p in net.parameters()]
            conv=np.einsum("nij,cij->nc",norm,w[:,0])+b
            manually=expit(np.maximum(0,conv)@v[0]+c)
            dif=np.max(abs(manually-scores(net,relative(reference))))
            assert dif<2e-6
            gaps.append(float(dif))
        by=results["joint_support_comparison"]["point_then_quadrature"][arm]
        for sampling in ("point","quadrature"):
            value=results["results"][sampling]
            assert value["admitted"]==17 and not value["missing"]
            model=value["models"][arm]
            assert model["threshold"]==thresholds[arm]
            for k,counts in model["counts"].items():
                assert counts["ship"]+counts["not_ship"]==17 and len(counts["ship_by_seed"])==len(SEEDS)
                table=by[k]
                assert sum(table.values())==17
                bound="only_first_inferred_ship" if sampling=="point" else "only_second_inferred_ship"
                assert table[bound]+table["both_inferred_ship"]==counts["ship"]
            cross=model["focused_then_signed_RD"]
            assert sum(cross.values())==17
            assert cross["both_inferred_ship"]+cross["only_first_inferred_ship"]==model["counts"]["focused"]["ship"]
            assert cross["both_inferred_ship"]+cross["only_second_inferred_ship"]==model["counts"]["signed"]["ship"]
    value=dict(result_sha256=hashlib.sha256((HERE/"results.json").read_bytes()).hexdigest(), common_n=17,
               published_arm_and_paired_count_identities=True,locked_source_thresholds_match=True,
               source_weight_parameter_hashes_checked=len(gaps),synthetic_normalization_and_forward_tests_each=400,
               max_independent_numpy_vs_torch_probability_difference=max(gaps),
               measurement_replay="Evaluation checks each of 17 reconstructed radar window center contrasts in all four fields using a second interpolation implementation, and both the original geographic and signal receipts.")
    (HERE/"verification.json").write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

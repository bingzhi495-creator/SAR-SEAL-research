"""Check aggregate replay, ceiling arithmetic, solver attainability and the original scores."""
from materialize import HERE,PROJECT,DAYS,read,write


def run():
    blind=read(HERE/"blind.json")
    output={}
    for day in DAYS:
        rec=read(HERE/f"results_{day}.json")
        old=read(HERE.parent/"scandinavia_candidate_context"/f"results_{day}.json")
        n=rec["reference_count"]
        methods=rec["scores"]
        assert n==old["known_vessels"]
        for r in ("120","240"):
            assert methods["cnn_low"][r]["matches"]==old["working_points"]["low"]["measures"]["cnn"][r]["hits"]
            assert methods["cnn_after"][r]["matches"]==old["all_retained_proposals"][r]["hits"]
            if day==DAYS[0]:
                prev=read(PROJECT/"denmark_rd_blind_search/results.json")["outcomes"]["rd"]["one_per_100"]
            else:
                prev=read(PROJECT/"october_reference_scoring/results.json")["methods"]["rd_capped"]
            assert methods["classic_low"][r]["matches"]==prev[f"within_{r}m"]["reference_matches"]
        for name,m in methods.items():
            assert sum(m["closest_same_burst_counts_le120_le200_le240_le360_beyond"])==n
            for r in ("120","200","240"):
                t=m[r]
                assert t["matches"]+t["misses"]==n
                assert t["matches"]+t["unassociated"]==m["total"]
                assert t["ambiguous_matched_identity_count"]==0
                if name.startswith("union_"):
                    assert t["simultaneously_feasible_with_240m_suppression"]==t["matches"]
        for k,table in rec["reference_overlap"].items():
            a,b=k.split("__")
            for r,t in table.items():
                assert sum(t.values())==n
                assert t["both"]+t["classic_only"]==methods[a][r]["matches"]
                assert t["both"]+t["cnn_only"]==methods[b][r]["matches"]
        assert methods["mixed_low"]["total"]==sum(blind["dates"][day]["final_mix_alarms_by_branch"])
        output[day]=dict(prior_autonomous_low_scores_exact=True,prior_cnn_whole_pool_scores_exact=True,
                         every_report_count_balances=True,all_matched_identity_sets_unique=True,
                         union_attainable_with_cross_branch_separation_all_radii=True)
    write(HERE/"verification.json",output)


if __name__=="__main__":
    run()

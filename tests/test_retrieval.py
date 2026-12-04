from app.retrieval import reciprocal_rank_fusion


def test_rrf_rewards_items_ranked_by_both_methods():
    scores = reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]])
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert set(ranked[:2]) == {1, 3}
    assert scores[4] < scores[3]


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == {}

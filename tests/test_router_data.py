from router.build_train_data import TEMPLATES, build, label


def test_labels_follow_the_triage_rubric():
    rows = build(n=600, seed=1)
    for r in rows:
        assert (r["priority"] == "urgent") == r["needs_human"]
        if r["sentiment"] == "angry" and not r["needs_human"]:
            assert r["priority"] == "high"
    assert {r["intent"] for r in rows} == {t.intent for t in TEMPLATES}


def test_build_is_deterministic_and_unique():
    a, b = build(n=200, seed=3), build(n=200, seed=3)
    assert a == b
    assert len({r["message"] for r in a}) == 200


def test_priority_rule():
    t = next(t for t in TEMPLATES if t.money)
    assert label(t, "neutral", False)["priority"] == "high"
    q = next(t for t in TEMPLATES if t.intent == "policy_question")
    assert label(q, "neutral", False)["priority"] == "low"
    assert label(q, "frustrated", False)["priority"] == "medium"

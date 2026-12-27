import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from ranking import smoothed_rating, aspect_score, check_constraints, final_score, parse_prefs


def test_few_reviews_pulled_to_global_mean():
    assert abs(smoothed_rating(5.0, 2, 4.0) - 4.0) < 0.1          # 2 reviews: almost the global mean
    assert smoothed_rating(5.0, 5000, 4.0) > 4.9                  # 5000 reviews: almost its own rating


def test_many_reviews_beats_few_at_same_rating():
    assert smoothed_rating(4.5, 3000, 4.0) > smoothed_rating(4.8, 12, 4.0)


def test_aspect_score_prior():
    assert aspect_score(1, 0) < 0.8
    assert aspect_score(0, 0) == 0.5
    assert aspect_score(30, 2) > aspect_score(3, 0)


def test_constraints_unknown_is_unverified_not_assumed():
    ok, unver, failed = check_constraints({"capacity_ml_parsed": "750", "price_inr": ""}, min_capacity=500, max_price=900)
    assert ok and unver == ["price"] and failed == []


def test_constraints_fail():
    ok, unver, failed = check_constraints({"capacity_ml_parsed": "350"}, min_capacity=500)
    assert not ok and failed == ["capacity"]


def test_final_score_uses_prefs():
    good = final_score(0.8, {"leakage": 0.9}, {"leakage": 3})
    bad = final_score(0.8, {"leakage": 0.2}, {"leakage": 3})
    assert good > bad
    assert final_score(0.8, {}, {}) == 0.8


def test_parse_prefs():
    assert parse_prefs("insulation=3,leakage=2") == {"insulation": 3.0, "leakage": 2.0}

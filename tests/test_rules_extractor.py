from toyrec.extract import rules
from toyrec.extract.schema import PreferenceForm, parse_form


def test_report_example():
    f = rules.extract("my son is 5 and loves cars, something he can learn from, under Rs 5,000. Nothing with small parts please")
    assert f.child_age_years == 5
    assert f.budget_max_lkr == 5000
    assert "cars" in f.interests
    assert f.product_type == "vehicles"
    assert f.avoid == ["small_parts"]


def test_months_and_k_budget():
    f = rules.extract("gift for an 18 month old baby girl, max 3k rupees, no batteries")
    assert f.child_age_years == 1.5
    assert f.budget_max_lkr == 3000
    assert f.avoid == ["batteries"]


def test_missing_fields_stay_empty():
    f = rules.extract("something fun please")
    assert f == PreferenceForm()


def test_parse_form_rejects_bad_json():
    assert parse_form("not json") is None
    assert parse_form('{"child_age_years": "five"}') is None
    assert parse_form('Sure! {"child_age_years": 5, "interests": ["Cars"]}').interests == ["cars"]


def test_small_explicit_rupee_budget_is_read_but_bare_small_number_is_not():
    assert rules.extract("toy for a 5 year old under Rs 50").budget_max_lkr == 50
    assert rules.extract("something under 5 for my son").budget_max_lkr is None


def test_numeric_interests_are_dropped():
    assert PreferenceForm(interests=["educational toy", "5000.0", "Cars"]).interests == ["educational toy", "cars"]

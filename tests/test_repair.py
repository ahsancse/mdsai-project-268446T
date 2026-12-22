"""Quote repair (round 9): sentence-level, deterministic, no model."""
from toyrec.explain.repair import fact_coverage, quote_overlap, repair, tokens

F = {"title": "Wooden Train Set with Bridge", "category": "Vehicles", "age": "3-6 years", "price": "Rs 6,000",
     "rating": "4.7/5 from 2,100 ratings"}
QS = [{"id": "R1", "text": "My 3 year old plays with it every day."}, {"id": "R2", "text": "The pieces are big and sturdy."}]
FACTS = "This is the Wooden Train Set with Bridge, listed in Vehicles for ages 3-6 years at Rs 6,000 and rated 4.7/5 from 2,100 ratings."


def test_faithful_answer_is_unchanged():
    text = f"{FACTS} One reviewer says their 3 year old plays with it every day [R1]. Another says the pieces are big and sturdy [R2]."
    assert repair(text, F, QS) == (text, [])


def test_embellished_review_sentence_becomes_the_quote():
    text = f"{FACTS} One reviewer says it is a perfect gift for toddlers who love trains [R2]."
    fixed, notes = repair(text, F, QS)
    assert fixed.endswith('One parent wrote: "The pieces are big and sturdy." [R2].') and "perfect" not in fixed and notes


def test_wrong_citation_is_replaced_by_the_cited_quote():
    fixed, _ = repair(f"{FACTS} One reviewer says the pieces are big and sturdy [R1].", F, QS)
    assert '"My 3 year old plays with it every day." [R1]' in fixed


def test_fact_sentence_beyond_the_facts_becomes_the_template_facts():
    fixed, notes = repair("This lovely handcrafted railway is perfect for imaginative toddlers. Kids adore it [R1].", F, QS)
    assert fixed.startswith("Wooden Train Set with Bridge (Vehicles) is recommended for ages 3-6 years") and len(notes) == 2


def test_non_english_quote_is_kept_in_the_original():
    qs = [{"id": "R1", "text": "puthata aurudu 9, school ekata yanna kalin desk eke dinosaur war karanawa haha."}]
    fixed, _ = repair(f"{FACTS} One parent says their son plays dinosaur war on his desk before school [R1].", F, qs)
    assert "puthata aurudu 9" in fixed


def test_an_answer_without_a_citation_gets_a_quote():
    fixed, notes = repair(FACTS, F, QS)
    assert "[R1]" in fixed and "quote added" in notes


def test_helpers():
    assert quote_overlap("One reviewer says their 3 year old plays with it every day [R1].", QS[0]["text"]) == 1.0
    assert fact_coverage(FACTS, F, {"list", "rat", "ages"}) == 1.0 and "reviewer" not in tokens("One reviewer says hello")

from toyrec.explain.writer import check

F = {"title": "Race Track Set", "category": "Vehicles", "age": "3-8 years", "price": "Rs 4,500", "rating": "4.6/5 from 1,200 ratings"}
Q = [{"id": "R1", "text": "My 4 year old plays with it every day."}]


def test_grounded_text_passes():
    assert check("This race track suits a 4 year old and costs Rs 4,500. A parent says their child plays daily [R1].", F, Q) == []


def test_invented_number_and_missing_citation_fail():
    problems = check("Great for ages 10 and up, only Rs 2,000 and very durable for every child.", F, Q)
    assert any("10" in p for p in problems) and any("2,000" in p for p in problems)
    assert "no review citation" in problems


def test_unknown_citation_fails():
    assert "unknown citation R3" in check("Kids love it according to one parent review here [R3].", F, Q)


def test_numbers_from_the_request_are_allowed():
    text = "Good for your 7 year old: rated 4.6/5 and a parent says their child plays daily [R1]."
    assert check(text, F, Q, request="dinosaur toys for my 7yo son") == []
    assert any("7" in p for p in check(text, F, Q, request=""))      # 7 is neither in the evidence nor the request

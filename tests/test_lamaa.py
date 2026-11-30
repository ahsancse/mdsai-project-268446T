"""Lamaa World chat parsing and anonymisation (toyrec.lamaa) on made-up messages."""
from __future__ import annotations

from toyrec.lamaa import (
    NUM_TOKEN,
    PHONE_TOKEN,
    PII_TOKEN,
    anonymise,
    conv_id,
    is_ad_default,
    looks_like_order_details,
    parse_chat,
    script,
    scrub,
)

CHAT = """[10/13/26, 5:06:54 PM] +94 70 000 0000: Hello! Can I get more info on this?
[10/13/26, 5:07:11 PM] +94 70 000 0000: kiyada
[10/13/26, 5:53:02 PM] You: Thank you for contacting us!
[10/13/26, 5:53:26 PM] - This chat started from an ad on Meta.
[10/13/26, 5:53:49 PM] You: To order send your
Name
Address
Phone Number
[10/13/26, 5:54:07 PM] You: <image omitted>
[10/13/26, 5:55:00 PM] +94 70 000 0000: Test Person
12 Example Road, Galle
0700000000
[10/13/26, 5:56:00 PM] +94 70 000 0000: අවුරුදු 2 babata puluwanda"""


def test_parse_chat():
    m = parse_chat(CHAT)
    assert [x["who"] for x in m] == ["customer", "customer", "staff", "staff", "staff", "customer", "customer"]
    assert m[3]["text"].count("\n") == 3 and m[4]["kind"] == "media"       # continuation lines joined; notice dropped
    assert m[0]["ts"] == "2026-10-13T17:06:54"


def test_anonymise_masks_order_details_and_keeps_no_raw_text():
    a = anonymise(parse_chat(CHAT))
    assert all("text" not in x for x in a)
    assert a[0]["ad_default"] and not a[1]["ad_default"]
    assert a[5]["pii"] and a[5]["clean"] == PII_TOKEN
    assert not a[6]["pii"] and "babata" in a[6]["clean"]
    assert "0700000000" not in " ".join(x["clean"] for x in a)


def test_scrub_and_detectors():
    assert scrub("call 077 123 4567 now") == f"call {PHONE_TOKEN} now"
    assert scrub("order 12345678") == f"order {NUM_TOKEN}"
    assert scrub("Rs 4500 for 2") == "Rs 4500 for 2"                       # prices and small numbers stay
    assert looks_like_order_details("A. Person\n5 Temple Road\nKandy", after_prompt=False)
    assert not looks_like_order_details("Delivery kiyada", after_prompt=True)
    assert is_ad_default("Hello! Can I get more info on this?")
    assert (script("kiyada"), script("කීයද"), script("අවුරුදු 2 babata"), script("👍 12")) == ("latin", "sinhala", "mixed", "none")
    assert conv_id("+94 70 000 0000", "s1") != conv_id("+94 70 000 0000", "s2")


def test_media_dates_and_name_blocks():
    m = parse_chat("[10/13/26, 5:06:54 PM] +94 70 000 0000: <voice message omitted>\n[10/13/26, 5:07:54 PM] +94 70 000 0000: video ekak ewanna")
    assert [x["kind"] for x in m] == ["media", "text"]                     # asking for a video is text, not media
    assert scrub("dob 2020.10.14") == "dob <DATE>"
    assert looks_like_order_details("A. B. Person\nSometown\nGrade 1", after_prompt=False)
    assert not looks_like_order_details("price kiyada?\ndelivery?\ncolour?", after_prompt=False)

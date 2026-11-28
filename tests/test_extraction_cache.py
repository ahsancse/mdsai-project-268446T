from toyrec.extract import cache
from toyrec.extract.schema import PreferenceForm


def test_roundtrip_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "PATH", tmp_path / "x.jsonl")
    monkeypatch.setattr(cache, "_mem", None)
    f = PreferenceForm(child_age_years=5, interests=["cars"])
    cache.put("llm", "model-a", "hello", f, {"tokens_in": 10, "raw": "not stored"})
    form, info = cache.get("llm", "model-a", "hello")
    assert form == f and info["cached"] and info["tokens_in"] == 10 and "raw" not in info
    assert cache.get("llm", "model-b", "hello") is None          # a different model never shares entries
    assert cache.get("slm", "model-a", "hello") is None
    monkeypatch.setattr(cache, "_mem", None)                       # survives a reload from disk
    assert cache.get("llm", "model-a", "hello")[0] == f

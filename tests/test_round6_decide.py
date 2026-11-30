"""Pre-registered round-6 choice rules (scripts/evaluation/round6_decide.py) on synthetic Stage B summaries."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def decide(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("round6_decide", ROOT / "scripts/evaluation/round6_decide.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stage_b = tmp_path / "stage_b"
    (stage_b / "runs").mkdir(parents=True)
    (tmp_path / "stage_a").mkdir()
    monkeypatch.setattr(mod, "STAGE_B", stage_b)
    monkeypatch.setattr(mod, "RES", tmp_path)
    rungs = [{"runtime": "mlx", "key": k, "outcome": "OK"} for k in ("q35_0p8b", "q35_2b", "q35_4b", "gr42_3b")]
    (tmp_path / "stage_a" / "ladder.json").write_text(json.dumps({"rungs": rungs}))
    return mod


def _meta(mod, role, key, cond=None, est=2.0, size=1.0):
    name = f"{role}__{key}__{cond}" if cond else f"{role}__{key}"
    (mod.STAGE_B / "runs" / f"{name}.meta.json").write_text(
        json.dumps({"server": {"estimate_gb": est, "size_gb": size}}))


def _reader_row(key, cond, score, json_valid=1.0, leak=0.0, errors=0, p95=0.5):
    return {"key": key, "condition": cond, "stratum": "all", "n": 498, "json_valid": json_valid,
            "thinking_leak": leak, "errors": errors, "latency_p95_s": p95, "form_score5": score,
            "form_score5_lo": score - 0.02, "form_score5_hi": score + 0.02}


def test_reader_smallest_within_margin(decide):
    rows = [_reader_row("q35_0p8b", "fs_json", 0.70), _reader_row("q35_2b", "fs_json", 0.79),
            _reader_row("q35_4b", "fs_json", 0.80), _reader_row("q35_2b", "fs_free", 0.785),
            _reader_row("baseline", "inproc", 0.95)]
    for r in rows:
        _meta(decide, "reader", r["key"], r["condition"], size={"q35_0p8b": 0.5, "q35_2b": 1.2}.get(r["key"], 2.8))
    d, out = decide.decide_reader(pd.DataFrame(rows))
    assert out["best"]["key"] == "q35_4b"                  # the baseline is never the best candidate
    assert out["choice"] == {"key": "q35_2b", "condition": "fs_json", "form_score5": 0.79, "params_b": 2.0}
    assert d.loc[d["key"] == "baseline", "role"].item() == "baseline"
    assert out["lora"] == ["q35_4b", "q35_2b"]


def test_reader_ineligible_runs_excluded(decide):
    rows = [_reader_row("q35_0p8b", "fs_json", 0.80, json_valid=0.98),      # JSON-valid below 0.99
            _reader_row("q35_2b", "fs_json", 0.80, leak=0.02),              # thinking leaks
            _reader_row("q35_4b", "fs_json", 0.78, p95=2.5),                # too slow
            _reader_row("gr42_3b", "fs_json", 0.70)]
    for r in rows:
        _meta(decide, "reader", r["key"], r["condition"])
    d, out = decide.decide_reader(pd.DataFrame(rows))
    assert d.set_index("key")["eligible"].to_dict() == {"q35_0p8b": False, "q35_2b": False, "q35_4b": False,
                                                         "gr42_3b": True}
    assert out["choice"]["key"] == "gr42_3b"


def test_reader_over_budget_and_lora_skips_done(decide):
    rows = [_reader_row("q35_2b", "fs_json", 0.80), _reader_row("q35_4b", "fs_json", 0.82),
            _reader_row("q35_4b", "lora", 0.85), _reader_row("lfm3_1p7b", "fs_json", 0.83)]
    for r in rows:
        _meta(decide, "reader", r["key"], r["condition"], est=6.0 if r["key"] == "q35_2b" else 3.0)
    d, out = decide.decide_reader(pd.DataFrame(rows))
    assert not d.set_index(["key", "condition"]).loc[("q35_2b", "fs_json"), "eligible"]
    assert out["choice"]["key"] == "lfm3_1p7b"             # 1.7B within 0.02 of the best (0.85)
    assert out["lora"] == []                               # lfm3 has no MLX build; q35_4b already has a LoRA run


def test_writer_choice(decide):
    rows = [{"key": k, "n_requests": 60, "n_expl": 180, "shown_share": s, "shown_share_lo": s - 0.05,
             "shown_share_hi": s + 0.05, "explain_p95_s": p} for k, s, p in
            [("q35_0p8b", 0.30, 2.0), ("q35_2b", 0.52, 3.0), ("q35_4b", 0.53, 4.0), ("gr42_3b", 0.60, 6.0),
             ("baseline", 0.10, 3.0)]]
    for r in rows:
        _meta(decide, "writer", r["key"])
    d, out = decide.decide_writer(pd.DataFrame(rows))
    assert out["best"]["key"] == "q35_4b"                  # gr42_3b is too slow (p95 6 s > 5 s)
    assert out["choice"]["key"] == "q35_2b"
    assert d.loc[d["key"] == "baseline", "role"].item() == "baseline"


def test_no_eligible_candidate(decide):
    rows = [_reader_row("q35_2b", "fs_json", 0.80, errors=1)]
    _meta(decide, "reader", "q35_2b", "fs_json")
    d, out = decide.decide_reader(pd.DataFrame(rows))
    assert out["choice"] is None and not d["chosen"].any()

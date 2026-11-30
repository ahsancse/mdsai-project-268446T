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


# ------------------------------------------------------------------------------------------------ Stage C adoption
def _stage_c(tmp_path, reader_gain, writer_own, writer_unsupported=0, n=40, ndcg_shift=0.0, slow=False):
    import numpy as np
    rng = np.random.default_rng(0)
    qids = [f"q{i:03d}" for i in range(n)]
    base = rng.uniform(0.5, 0.9, n)
    pq, ex = [], []
    for name, score, nd, ext, tot in (("M_slm_final", base, base, 0.2, 1.5),
                                      ("R", base + reader_gain + rng.normal(0, 0.02, n), base + ndcg_shift, 0.7, 1.5),
                                      ("W", base, base, 0.2, 3.0),
                                      ("P", base + reader_gain, base + ndcg_shift, 0.7, 9.0 if slow else 3.5)):
        for q, s, d in zip(qids, score, nd, strict=True):
            pq.append({"system": name, "qid": q, "form_score5": s, "ndcg@10": d, "extract_s": ext, "total_s": tot})
    for name, own in (("M_slm_final", 0), ("W", writer_own), ("P", writer_own)):
        for q in qids:
            for rank in range(3):
                is_own = rank < own
                ex.append({"system": name, "qid": q, "variant": "shown", "fallback": not is_own, "judged": True,
                           "n_claims": 5, "n_unsupported": writer_unsupported if is_own else 0})
    d = tmp_path / "stage_c"
    d.mkdir()
    pd.DataFrame(pq).to_csv(d / "per_query.csv", index=False)
    pd.DataFrame(ex).to_csv(d / "explanations_eval.csv", index=False)
    pd.DataFrame([{"system": s, "case": c, "expected": c < k} for s, k in (("M_slm_final", 11), ("P", 12))
                  for c in range(13)]).to_csv(d / "stress.csv", index=False)
    return d


def test_final_adopts_reader_and_writer(decide, tmp_path, monkeypatch):
    monkeypatch.setattr(decide, "system_gb", lambda name: 8.0)
    d, out = decide.decide_final(_stage_c(tmp_path, reader_gain=0.05, writer_own=2), "R", "W", "P", "M_slm_final")
    assert out["reader"]["adopted"] and out["writer"]["adopted"] and out["pipeline"]["adopted"]
    assert out["decision"] == "P replaces M_slm_final" and out["n_confirmatory_tests"] == 2
    assert out["writer"]["shown_share"] == pytest.approx(2 / 3)


def test_final_keeps_m2(decide, tmp_path, monkeypatch):
    monkeypatch.setattr(decide, "system_gb", lambda name: 8.0)
    # no reader gain; the writer shows its own text but 2 of 5 claims in it are unsupported
    d, out = decide.decide_final(_stage_c(tmp_path, reader_gain=0.0, writer_own=1, writer_unsupported=2),
                                 "R", "W", "P", "M_slm_final")
    checks = d.set_index(["component", "check"])["ok"].to_dict()
    assert not checks[("reader", "form_score5 gain (Holm)")]
    assert not checks[("writer", "shown unsupported claims")] and checks[("writer", "shown-share gain (Holm)")]
    assert not out["reader"]["adopted"] and not out["writer"]["adopted"]
    assert out["decision"] == "keep M_slm_final"


def test_final_pipeline_limits(decide, tmp_path, monkeypatch):
    monkeypatch.setattr(decide, "system_gb", lambda name: 11.0)          # over the 10 GB limit
    d, out = decide.decide_final(_stage_c(tmp_path, reader_gain=0.05, writer_own=2, ndcg_shift=-0.05, slow=True),
                                 "R", "W", "P", "M_slm_final")
    checks = d.set_index(["component", "check"])["ok"].to_dict()
    assert not checks[("reader", "NDCG@10 non-inferior")] and not out["reader"]["adopted"]
    assert out["writer"]["adopted"]
    assert not checks[("pipeline", "end-to-end p95 latency (s)")] and not checks[("pipeline", "all models (GB)")]
    assert out["decision"] == "keep M_slm_final"

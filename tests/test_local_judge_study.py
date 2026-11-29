"""Stage D local-judge study (scripts/evaluation/local_judge_study.py) with a fake judge: no server, no model.

Unit tests for the parse wrapper, the statistics, the cool-down and the identity guard; end-to-end runs with a fake
serving() and a fake local_llm.parse on the real audit pairs, cached grades and explanations (skipped without data).
"""
import hashlib
import importlib.util
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from toyrec import local_llm
from toyrec.config import DATA, EVAL, ROOT
from toyrec.eval import grounding, judge
from toyrec.eval.grounding import Claim, Judged, JudgedBatch
from toyrec.eval.judge import Grade, Grades
from toyrec.local_llm import LocalFailure

spec = importlib.util.spec_from_file_location("ljs", ROOT / "scripts/evaluation/local_judge_study.py")
ljs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ljs)

ST = {**ljs.DEFAULTS, "seed": 42, "n_boot": 500}
HAS_DATA = (DATA / "products.parquet").exists() and (ROOT / "results/round_final/runs.json").exists()


# ------------------------------------------------------------------------------------------------ parse wrapper
def test_wrapper_returns_an_empty_schema_object_on_local_failure(monkeypatch):
    def boom(*a, **kw):
        raise LocalFailure("invalid judge_relevance output: x", {"tokens_in": 5, "latency_s": 0.2})
    monkeypatch.setattr(local_llm, "parse", boom)
    monkeypatch.setattr(local_llm, "abort_reason", lambda: None)
    p = ljs.LocalParse("q35_4b", max_failures=5)
    p.start_part("D2")
    out, usage = p("q35_4b", "sys", "user", Grades, purpose="judge_relevance", effort="low", max_tokens=4000)
    assert out == Grades(grades=[]) and usage["usd"] == 0.0 and "invalid" in usage["error"]
    out, _ = p("q35_4b", "sys", "user", JudgedBatch, purpose="judge_grounding", effort="low", max_tokens=8000)
    assert out == JudgedBatch(items=[])
    assert [c["ok"] for c in p.calls] == [False, False]
    assert p.calls[0]["latency_s"] == 0.2 and p.calls[0]["part"] == "D2" and p.calls[0]["tokens_in"] == 5


def test_wrapper_uses_the_judge_role_and_stops_after_repeated_failures(monkeypatch):
    seen = []

    def fake(model, system, user, schema, purpose, effort="low", max_tokens=4000, role="judge", transport=None):
        seen.append((model, system, purpose, effort, max_tokens, role))
        if user == "fail":
            raise LocalFailure("judge server request failed (ConnectError: refused)")
        return schema(grades=[Grade(id="A", grade=2)]), {"latency_s": 1.0, "tokens_in": 10, "tokens_out": 3}
    monkeypatch.setattr(local_llm, "parse", fake)
    monkeypatch.setattr(local_llm, "abort_reason", lambda: None)
    p = ljs.LocalParse("q35_4b", max_failures=2)
    out, _ = p("q35_4b", "S", "ok", Grades, purpose="judge_relevance", effort="low", max_tokens=4000)
    assert out.grades[0].grade == 2 and seen[0] == ("q35_4b", "S", "judge_relevance", "low", 4000, "judge")
    p("q35_4b", "S", "fail", Grades, "judge_relevance")
    p("q35_4b", "S", "ok", Grades, "judge_relevance")             # a success resets the run of failures
    p("q35_4b", "S", "fail", Grades, "judge_relevance")
    with pytest.raises(ljs.StudyAborted, match="2 local judge calls failed in a row"):
        p("q35_4b", "S", "fail", Grades, "judge_relevance")


def test_wrapper_stops_at_once_on_a_monitor_abort(monkeypatch):
    def boom(*a, **kw):
        raise LocalFailure("monitor abort: swap grew by 2.1 GB")
    monkeypatch.setattr(local_llm, "parse", boom)
    monkeypatch.setattr(local_llm, "abort_reason", lambda: "swap grew by 2.1 GB")
    with pytest.raises(ljs.StudyAborted, match="monitor abort"):
        ljs.LocalParse("q35_4b", 5)("q35_4b", "S", "u", Grades, "judge_relevance")


def test_local_wrapper_can_never_write_the_official_caches():
    p = ljs.LocalParse("q35_4b", 5)
    with pytest.raises(ValueError, match="official cache"):
        judge.judge_pool([], {}, path=judge.JUDGMENTS, parse=p, model="q35_4b")
    with pytest.raises(ValueError, match="official cache"):
        grounding.judge([], cache_path=grounding.CACHE, parse=p, model="q35_4b")
    assert not ljs.LOCAL_DIR.resolve().is_relative_to((EVAL / "qrels").resolve())


# ------------------------------------------------------------------------------------------------ statistics
def test_vectorised_kappa_matches_weighted_kappa_and_cohen():
    rng = np.random.default_rng(0)
    for k in (2, 3):
        a = rng.integers(0, k, 200)
        b = np.where(rng.random(200) < 0.7, a, rng.integers(0, k, 200))
        conf = np.zeros((k, k))
        np.add.at(conf, (a, b), 1)
        ref = ljs.audit_stats().weighted_kappa(a, b, k)
        assert ljs.kappa_from_counts(conf) == pytest.approx(ref)
        assert ljs.kappa_w(a, b, k) == pytest.approx(ref)
        groups = np.arange(200) // 4
        lo, hi = ljs.kappa_ci(a, b, groups, k, ST)
        assert lo <= ref <= hi
        assert (lo, hi) == ljs.kappa_ci(a, b, groups, k, ST)      # seeded
        if k == 2:                                                  # k=2: Cohen's kappa
            po = (a == b).mean()
            pe = sum((a == i).mean() * (b == i).mean() for i in range(2))
            assert ljs.kappa_w(a, b, 2) == pytest.approx((po - pe) / (1 - pe))


def test_kappa_is_none_when_undefined():
    assert ljs.kappa_w([2, 2, 2], [2, 2, 2]) is None
    assert ljs.kappa_w([], []) is None
    assert ljs.kappa_ci([], [], [], 3, ST) == (None, None)
    assert ljs.agreement([], [], [], ST) == {"n": 0}


def test_agreement_fields():
    r = ljs.agreement([0, 1, 2, 2], [0, 2, 2, 0], ["q1", "q1", "q2", "q2"], ST)
    assert r["n"] == 4 and r["exact"] == 0.5 and r["within_1"] == 0.75 and r["binary"] == 0.75
    assert r["more_lenient_share"] == 0.25 and r["stricter_share"] == 0.25
    assert r["confusion_rater_rows_reference_cols"]["2"]["0"] == 1
    b = ljs.binary_agreement([0, 1, 1, 0], [0, 1, 0, 0], ["q1", "q1", "q2", "q3"], ST)
    assert b["agreement"] == 0.75 and b["rater_share_1"] == 0.5 and b["reference_share_1"] == 0.25
    assert b["agreement_ci_lo"] <= 0.75 <= b["agreement_ci_hi"]


def test_kendall():
    assert ljs.kendall([1, 2, 3], [10, 20, 30]) == 1.0
    assert ljs.kendall([1, 2, 3], [3, 2, 1]) == -1.0
    assert ljs.kendall([1, 1, 1], [1, 2, 3]) is None
    assert ljs.kendall([1], [1]) is None


def test_window_energy_and_peaks():
    samples = [{"t": 0.0, "sys_w": 10.0}, {"t": 1.0, "sys_w": 20.0, "cpu_temp_c": 60.0}, {"t": 2.0, "sys_w": 30.0},
               {"t": 5.0, "sys_w": 99.0, "cpu_temp_c": 99.0}]
    w = ljs.window(samples, 0.0, 2.0)
    assert w["energy_j"] == 40.0 and w["mean_sys_w"] == 20.0 and w["max_cpu_temp_c"] == 60.0 and w["n_samples"] == 3
    assert ljs.window([{"t": 0.5, "wired_gb": 3.0}], 0, 1)["energy_j"] is None       # no macmon


def test_num_rounds_and_drops_non_finite():
    assert ljs.num(1 / 3) == 0.333333 and ljs.num(float("nan")) is None and ljs.num(None) is None


# ------------------------------------------------------------------------------------------------ cool-down, identity
def test_cool_down_waits_until_cool(monkeypatch):
    temps = iter([{"cpu_temp_c": 80.0, "gpu_temp_c": 60.0}, {"cpu_temp_c": 72.0, "gpu_temp_c": None},
                  {"cpu_temp_c": 65.0, "gpu_temp_c": 55.0}])
    monkeypatch.setattr(ljs, "temperatures", lambda: next(temps))
    slept = []
    r = ljs.cool_down(True, ST, sleep=slept.append)
    cd = local_llm.cfg()["safety"]["cooldown"]
    assert slept == [cd["between_models_s"], ST["temp_poll_s"], ST["temp_poll_s"]]
    assert r["below_start_threshold"] is True and r["start_temps"]["cpu_temp_c"] == 65.0
    monkeypatch.setattr(ljs, "temperatures", lambda: None)          # no macmon: no temperature wait
    slept.clear()
    r = ljs.cool_down(False, ST, sleep=slept.append)
    assert slept == [] and r["below_start_threshold"] is None


def test_temperatures_from_one_macmon_sample(monkeypatch):
    class Done:
        stdout = json.dumps({"temp": {"cpu_temp_avg": 61.5, "gpu_temp_avg": 58.0}, "sys_power": 12.0}) + "\n"
    cmds = []
    monkeypatch.setattr(ljs.shutil, "which", lambda name: "/opt/homebrew/bin/macmon")
    monkeypatch.setattr(ljs.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or Done())
    assert ljs.temperatures() == {"cpu_temp_c": 61.5, "gpu_temp_c": 58.0}
    assert cmds == [["macmon", "pipe", "-s", "1", "-i", "500"]]
    monkeypatch.setattr(ljs.shutil, "which", lambda name: None)
    assert ljs.temperatures() is None


def test_identity_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(ljs, "LOCAL_DIR", tmp_path)
    assert ljs.check_identity("q35_4b", ST, write=False) == "new" and not list(tmp_path.iterdir())
    assert ljs.check_identity("q35_4b", ST, write=True) == "new"
    assert ljs.check_identity("q35_4b", ST, write=False) == "same"
    rec = json.loads((tmp_path / "identity_q35_4b.json").read_text())
    assert rec["file"].endswith("Q4_K_M.gguf") and rec["relevance_prompt"] == judge.PROMPT_VERSION
    rec["revision"] = "0" * 40
    (tmp_path / "identity_q35_4b.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="different model file or prompt"):
        ljs.check_identity("q35_4b", ST, write=False)


def test_cli_parsing():
    assert ljs.parse_parts("d2, D1") == ["D1", "D2"] and ljs.parse_parts("D4") == []
    with pytest.raises(SystemExit):
        ljs.parse_parts("D5")
    assert ljs.parse_judges(None) == ["q35_4b", "q35_9b"]
    with pytest.raises(SystemExit):
        ljs.parse_judges("q35_2b")                                  # not a judge candidate
    with pytest.raises(SystemExit) as e:
        ljs.main(["--help"])
    assert e.value.code == 0


# ------------------------------------------------------------------------------------------------ parts on toy data
def test_d2_ndcg_and_system_order(tmp_path):
    d2 = ljs.D2.__new__(ljs.D2)
    d2.st = ST
    d2.requests = [{"id": "q1", "text": "a"}, {"id": "q2", "text": "b"}]
    d2.claude = {"q1": {"A": 2, "B": 0, "C": 1}, "q2": {"D": 1, "E": 2}}
    runs = {"S1": {"q1": ["A", "C", "B"], "q2": ["E", "D"]}, "S2": {"q1": ["B", "C", "A"], "q2": ["D", "E"]},
            "S3": {"q1": ["C", "A", "B"], "q2": ["E", "D"]}}
    d2.runs_path = tmp_path / "runs.json"
    d2.runs_path.write_text(json.dumps(runs))
    same = d2.ndcg(d2.claude)
    assert same["kendall_tau_all"] == 1.0 and same["mean_abs_ndcg_diff"] == 0.0
    assert same["order_claude"] == same["order_local"] == ["S1", "S3", "S2"]
    assert same["kendall_tau_final"] is None                        # none of the 4 final systems in this toy run
    flipped = d2.ndcg({"q1": {"A": 0, "B": 2, "C": 1}, "q2": {"D": 2, "E": 1}})
    assert flipped["kendall_tau_all"] == -1.0 and flipped["mean_abs_ndcg_diff"] > 0
    assert flipped["systems"]["S2"]["ndcg_local"] == 1.0


def test_d3_agreement_and_writer_ranking(tmp_path, monkeypatch):
    monkeypatch.setattr(ljs, "LOCAL_DIR", tmp_path)
    S, U = {"claim": "x", "label": "supported"}, {"claim": "y", "label": "unsupported"}
    d3 = ljs.D3.__new__(ljs.D3)
    d3.st = ST
    d3.rows = [{"round": "r", "system": "A", "variant": "shown", "qid": "q1", "key": "k1", "claude": [S, S]},
               {"round": "r", "system": "A", "variant": "shown", "qid": "q2", "key": "k2", "claude": [S, U]},
               {"round": "r", "system": "B", "variant": "shown", "qid": "q1", "key": "k3", "claude": [U, U]},
               {"round": "r", "system": "B", "variant": "raw_model", "qid": "q3", "key": "k3", "claude": [U, U]},
               {"round": "r", "system": "C", "variant": "shown", "qid": "q3", "key": "k4", "claude": []}]
    d3.first = {}
    for r in d3.rows:
        d3.first.setdefault(r["key"], r)
    d3.sample, d3.n_items = ["k1", "k2", "k3", "k4"], 4
    with (tmp_path / "grounding_q35_4b.jsonl").open("w") as f:
        for k, c in {"k1": [S], "k2": [S, S], "k3": [U, S]}.items():           # k4 unjudged
            f.write(json.dumps({"key": k, "claims": c}) + "\n")
    r = d3.analyse("q35_4b")
    assert r["coverage"] == {"n_items": 4, "n_judged": 3, "share": 0.75}
    assert r["any_unsupported"]["n"] == 3 and r["any_unsupported"]["agreement"] == pytest.approx(2 / 3, abs=1e-6)
    u = r["unsupported_rate"]
    assert u["n"] == 3 and u["mean_abs_diff"] == pytest.approx(1 / 3, abs=1e-6)
    assert u["claim_weighted_claude"] == pytest.approx(3 / 6) and u["claim_weighted_local"] == pytest.approx(1 / 5)
    w = r["writer_ranking"]
    assert w["groups"]["B/shown"]["rate_claude"] == 1.0 and w["groups"]["B/shown"]["rate_local"] == 0.5
    assert w["order_claude"][0] == "A/shown" and "C/shown" not in w["groups"] and w["n_groups"] == 3
    assert d3.missing("q35_4b") == ["k4"] and d3.calls_needed(["k4"]) == 1


# ------------------------------------------------------------------------------------------------ end to end (fake judge)
class FakeMonitor:
    def __init__(self):
        self.t0, self.aborted = time.time(), None
        self.samples = [{"t": i / 1000, "sys_w": 20.0, "gpu_w": 8.0, "cpu_temp_c": 60.0, "wired_gb": 5.0}
                        for i in range(120_000)]                    # 1 kHz for 2 minutes: fake parts take ms


class FakeJudge:
    """Answers judge_pool and grounding.judge prompts with the official Claude grades / claims (a perfect judge),
    optionally failing on chosen product ids."""

    def __init__(self, fail_ids=()):
        reqs = [json.loads(line) for line in open(EVAL / "queries" / "parent_requests.jsonl")]
        self.qid = {r["text"]: r["id"] for r in reqs}
        self.grades = judge.load_judgments(reqs)
        self.claims = grounding._load()
        self.fail_ids, self.calls = set(fail_ids), []

    def __call__(self, model, system, user, schema, purpose, effort="low", max_tokens=4000, role="judge", transport=None):
        self.calls.append((model, purpose, role, system))
        usage = {"latency_s": 0.01, "tokens_in": len(user) // 4, "tokens_out": 20, "finish_reason": "stop"}
        if purpose == "judge_relevance":
            assert system == judge.SYSTEM and role == "judge"
            text = re.search(r'^Parent request: "(.*)"\n\nCandidates:\n', user, re.S).group(1)
            ids = re.findall(r"^\[([A-Z0-9]+)\] ", user, re.M)
            if self.fail_ids & set(ids):
                raise LocalFailure("invalid judge_relevance output: truncated", usage)
            q = self.qid[text]
            return Grades(grades=[Grade(id=a, grade=self.grades[q][a]) for a in ids]), usage
        assert system == grounding.SYSTEM and purpose == "judge_grounding"
        listing = user.removesuffix("\n\nReturn the claims for every id.")
        items = []
        for block in listing.split("### id ")[1:]:
            j, rest = block.split("\nEVIDENCE:\n", 1)
            ev, text = rest.split("\nEXPLANATION:\n", 1)
            key = grounding._key(text.removesuffix("\n\n"), ev)
            if key in self.claims:
                items.append(Judged(id=int(j), claims=[Claim(**c) for c in self.claims[key]]))
        return JudgedBatch(items=items), usage


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The study with temporary output dirs, a fake server and a perfect fake judge."""
    monkeypatch.setattr(ljs, "LOCAL_DIR", tmp_path / "local_judge")
    monkeypatch.setattr(ljs, "STAGE_DIR", tmp_path / "stage_d")
    served = []

    @contextmanager
    def fake_serving(role, key, fmt="gguf", quant="q4_k_m", adapter=None, cpu=False, run_id=None, out_dir=None,
                     check=True):
        served.append((role, key, fmt, quant, out_dir))
        if key in state["cannot_start"]:
            raise LocalFailure("pre-flight failed: swap (11.8 GB used)")
        yield {"role": role, "port": 8093, "runtime": "llama_cpp", "model_key": key, "format": fmt, "quant": quant,
               "adapter": None, "pid": 1, "log": "logs/local_servers/x.log", "load_s": 1.0, "estimate_gb": 4.4,
               "size_gb": 2.8, "monitor": FakeMonitor(), "run_id": f"judge_{key}", "runtime_version": "test",
               "ctx": 8192, "device": "gpu"}
    state = {"served": served, "cannot_start": set(), "preflight_fail": set(), "cooled": [], "judge": FakeJudge()}
    monkeypatch.setattr(ljs, "serving", fake_serving)
    monkeypatch.setattr(ljs, "preflight_now", lambda key, st: (4.4, 5.0, ["swap (11.8 GB used)"]
                                                               if key in state["preflight_fail"] else []))
    monkeypatch.setattr(ljs, "cool_down", lambda between, st: state["cooled"].append(between)
                        or {"waited_s": 0.0, "start_temps": None})
    monkeypatch.setattr(local_llm, "parse", lambda *a, **kw: state["judge"](*a, **kw))
    monkeypatch.setattr(local_llm, "warm", lambda role: None)
    monkeypatch.setattr(local_llm, "abort_reason", lambda: None)
    return state


@pytest.mark.skipif(not HAS_DATA, reason="needs the catalogue and the round results")
def test_end_to_end_with_a_perfect_fake_judge(study):
    before = {p: md5(p) for p in (judge.JUDGMENTS, grounding.CACHE)}
    assert ljs.main(["--judges", "q35_4b"]) == 0
    assert study["served"] == [("judge", "q35_4b", "gguf", "q4_k_m", ljs.STAGE_DIR)]
    d1, d2, d3, d4 = (json.loads((ljs.STAGE_DIR / f"d{i}.json").read_text()) for i in range(1, 5))
    j1, j2, j3 = d1["judges"]["q35_4b"], d2["judges"]["q35_4b"], d3["judges"]["q35_4b"]
    assert d1["n_items"] == 120 and d1["claude_grade_counts"] == {"0": 40, "1": 40, "2": 40}
    assert j1["coverage"]["share"] == 1.0 and j1["vs_claude"]["kappa_w"] == 1.0 and j1["vs_claude"]["exact"] == 1.0
    assert j1["vs_consensus"]["kappa_w"] == pytest.approx(d1["reference"]["claude_vs_consensus"]["kappa_w"])
    assert j1["single_vs_batched"]["n"] == 120 and j1["single_vs_batched"]["exact"] == 1.0
    assert j2["coverage"]["n_items"] == d2["n_items"] and j2["coverage"]["share"] == 1.0
    assert j2["vs_claude"]["kappa_w"] == 1.0 and j2["vs_claude"]["kappa_w_ci_lo"] == 1.0
    assert j2["ndcg"]["kendall_tau_all"] == 1.0 and j2["ndcg"]["kendall_tau_final"] == 1.0
    assert j2["ndcg"]["mean_abs_ndcg_diff"] == 0.0 and set(j2["ndcg"]["order_final_claude"]) == set(ljs.FINAL_SYSTEMS)
    assert j3["coverage"]["n_judged"] == d3["n_items"] == 300
    assert j3["any_unsupported"]["agreement"] == 1.0 and j3["any_unsupported"]["kappa"] == 1.0
    assert j3["unsupported_rate"]["mean_abs_diff"] == 0.0 and j3["writer_ranking"]["kendall_tau"] == 1.0
    assert j1["identity"]["model_key"] == "q35_4b"
    # D4: per-item latency and energy of each part vs the Claude judge's logged costs
    t = d4["judges"]["q35_4b"]
    assert t["D1"]["items"] == 120 and t["D1"]["calls"] == 120 and t["D2"]["graded"] == d2["n_items"]
    assert t["D3"]["energy_j_per_item"] == pytest.approx(20.0 * t["D3"]["wall_s"] / 300, abs=0.01)
    assert t["D2"]["usd_per_item"] == 0.0 and t["D1"]["max_cpu_temp_c"] == 60.0
    assert d4["claude"]["judge_relevance"]["usd_per_item"] > 0 and d4["claude"]["judge_grounding"]["calls"] > 0
    summary = (ljs.STAGE_DIR / "summary.csv").read_text().splitlines()
    assert summary[0] == "judge,part,metric,value,ci_lo,ci_hi,n"
    assert any(line.startswith("q35_4b,D2,kendall_tau_final,1.0") for line in summary)
    assert any(line.startswith("claude,D1,kappa_w_vs_consensus,") for line in summary)
    calls = [json.loads(line) for line in open(ljs.STAGE_DIR / "calls.jsonl")]
    assert len(calls) == sum(t[p]["calls"] for p in ("D1", "D2", "D3")) and all(c["ok"] for c in calls)
    assert {p.name for p in ljs.LOCAL_DIR.iterdir()} == {"audit_q35_4b.jsonl", "relevance_q35_4b.jsonl",
                                                          "grounding_q35_4b.jsonl", "identity_q35_4b.json"}
    assert {p: md5(p) for p in before} == before                  # the official caches are untouched
    # a second run finds everything cached: the judge is not served again, the reports are rebuilt
    n_calls = len(study["judge"].calls)
    assert ljs.main(["--judges", "q35_4b"]) == 0
    assert len(study["served"]) == 1 and len(study["judge"].calls) == n_calls
    assert json.loads((ljs.STAGE_DIR / "d2.json").read_text())["judges"]["q35_4b"]["vs_claude"]["kappa_w"] == 1.0
    # --parts D4 rebuilds only d4.json and summary.csv
    assert ljs.main(["--parts", "D4", "--judges", "q35_4b"]) == 0


@pytest.mark.skipif(not HAS_DATA, reason="needs the catalogue and the round results")
def test_failed_items_stay_unjudged_and_are_retried(study):
    audit = [json.loads(line) for line in open(ljs.AUDIT_DIR / "sample_key.jsonl")]
    fail = {audit[0]["asin"], audit[5]["asin"]}
    study["judge"] = FakeJudge(fail_ids=fail)
    assert ljs.main(["--parts", "D1", "--judges", "q35_4b"]) == 0
    j1 = json.loads((ljs.STAGE_DIR / "d1.json").read_text())["judges"]["q35_4b"]
    assert j1["coverage"]["n_judged"] == 120 - len(fail) and j1["vs_claude"]["kappa_w"] == 1.0
    assert not (ljs.STAGE_DIR / "d2.json").exists()
    timing = [json.loads(line) for line in open(ljs.STAGE_DIR / "timing.jsonl")]
    assert timing[-1]["n_failed_calls"] == len(fail) and timing[-1]["n_graded"] == 120 - len(fail)
    study["judge"] = FakeJudge()
    assert ljs.main(["--parts", "D1", "--judges", "q35_4b"]) == 0
    j1 = json.loads((ljs.STAGE_DIR / "d1.json").read_text())["judges"]["q35_4b"]
    assert j1["coverage"]["share"] == 1.0
    assert json.loads((ljs.STAGE_DIR / "d4.json").read_text())["judges"]["q35_4b"]["D1"]["runs"] == 2


@pytest.mark.skipif(not HAS_DATA, reason="needs the catalogue and the round results")
def test_failed_preflight_is_skipped_before_any_wait_and_an_abort_stops_the_study(study, monkeypatch):
    study["preflight_fail"] = {"q35_4b"}
    marker = {}                                                     # the monitor writes ABORT during the 9b run

    def aborting(*a, **kw):
        marker["reason"] = "memory pressure level 4"
        raise LocalFailure("monitor abort: memory pressure level 4")
    monkeypatch.setattr(local_llm, "parse", aborting)
    monkeypatch.setattr(local_llm, "abort_reason", lambda: marker.get("reason"))
    assert ljs.main(["--parts", "D1", "--judges", "q35_4b,q35_9b"]) == 3
    assert [s[1] for s in study["served"]] == ["q35_9b"]            # 4b failed its pre-flight: never served
    assert study["cooled"] == [False]                               # ... and no cool-down was spent on it
    runs = [json.loads(line) for line in open(ljs.STAGE_DIR / "runs.jsonl")]
    assert [(r["judge"], r["status"]) for r in runs] == [("q35_4b", "failed"), ("q35_9b", "aborted")]
    assert "pre-flight failed" in runs[0]["error"]
    timing = [json.loads(line) for line in open(ljs.STAGE_DIR / "timing.jsonl")]
    assert timing[-1]["stopped"].startswith("monitor abort") and timing[-1]["n_graded"] == 0
    d1 = json.loads((ljs.STAGE_DIR / "d1.json").read_text())
    assert d1["judges"]["q35_9b"]["coverage"]["n_judged"] == 0 and d1["judges"]["q35_9b"]["vs_claude"] == {"n": 0}
    assert d1["judges"]["q35_4b"]["identity"] is None                # never served: no identity recorded


@pytest.mark.skipif(not HAS_DATA, reason="needs the catalogue and the round results")
def test_abort_while_loading_stops_and_a_load_failure_moves_on(study, monkeypatch):
    study["cannot_start"] = {"q35_4b"}
    assert ljs.main(["--parts", "D1", "--judges", "q35_4b,q35_9b"]) == 1       # 4b could not load, 9b graded
    runs = [json.loads(line) for line in open(ljs.STAGE_DIR / "runs.jsonl")]
    assert [(r["judge"], r["status"]) for r in runs] == [("q35_4b", "failed"), ("q35_9b", "done")]
    assert study["cooled"] == [False, False]                        # no model ran before 9b: no gap needed
    study["cannot_start"] = {"q35_4b", "q35_9b"}
    (ljs.LOCAL_DIR / "audit_q35_9b.jsonl").unlink()
    monkeypatch.setattr(local_llm, "abort_reason", lambda: "GPU-wired memory 16.2 GB >= 16 GB")
    assert ljs.main(["--parts", "D1", "--judges", "q35_9b,q35_4b"]) == 3       # abort while loading: stop
    runs = [json.loads(line) for line in open(ljs.STAGE_DIR / "runs.jsonl")]
    assert [(r["judge"], r["status"]) for r in runs[2:]] == [("q35_9b", "aborted")]


@pytest.mark.skipif(not HAS_DATA, reason="needs the catalogue and the round results")
def test_dry_run_writes_nothing(study, capsys):
    assert ljs.main(["--dry-run", "--judges", "q35_4b"]) in (0, 1)
    out = capsys.readouterr().out
    assert "D1: 120 audit pairs" in out and "D3: 300 of" in out and "items to grade" in out
    assert not ljs.LOCAL_DIR.exists() and not ljs.STAGE_DIR.exists() and study["served"] == []

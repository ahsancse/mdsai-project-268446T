"""Stage B screening script (scripts/evaluation/local_screen.py): option resolution, dev-set selection, records,
summaries, strict stop, cool-down and in-process guards. Every server, monitor and model call is mocked."""
import importlib.util
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

import toyrec
from toyrec import local_llm, local_monitor, local_serve, pipeline
from toyrec.extract import slm
from toyrec.extract.schema import PreferenceForm

ROOT = Path(toyrec.__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/evaluation/local_screen.py"
spec = importlib.util.spec_from_file_location("local_screen", SCRIPT)
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)

GOLD = {"child_age_years": 5.0, "budget_max_lkr": 8000.0, "interests": ["trains"], "product_type": "vehicles", "avoid": []}


def _row(i: int, flag: str | None) -> dict:
    r = {"messages": [{"role": "system", "content": "Fill the toy preference form as JSON."},
                      {"role": "user", "content": f"request number {i} about wooden trains for a five year old"},
                      {"role": "assistant", "content": json.dumps(GOLD)}]}
    if flag:
        r[flag] = True
    return r


@pytest.fixture
def dev(tmp_path, monkeypatch):
    """Six dev rows (2 per stratum), a temporary stage folder; no git, no cool-down waits."""
    flags = ["distilled", None, "paraphrased", "distilled", None, "paraphrased"]
    path = tmp_path / "valid.jsonl"
    path.write_text("".join(json.dumps(_row(i, f)) + "\n" for i, f in enumerate(flags)))
    monkeypatch.setattr(ls, "dev_path", lambda: path)
    monkeypatch.setattr(ls, "STAGE", tmp_path / "stage_b")
    monkeypatch.setattr(ls, "git_state", lambda: {"git_commit": "test"})
    monkeypatch.setattr(ls, "cooldown", lambda first: {"first": first})
    monkeypatch.setattr(local_llm, "abort_reason", lambda: None)
    return tmp_path


class FakeMonitor:
    aborted = None

    def summary(self, n_requests=None):
        return {"run_id": "fake", "aborted": None, "n": n_requests}


@pytest.fixture
def servers(monkeypatch):
    calls = []

    @contextmanager
    def fake_serving(role, key, fmt="gguf", quant="q4_k_m", adapter=None, cpu=False, run_id=None, out_dir=None,
                     check=True):
        calls.append({"role": role, "key": key, "fmt": fmt, "quant": quant, "adapter": adapter, "out_dir": out_dir})
        yield {"role": role, "port": 8091, "runtime": "llama_cpp", "model_key": key, "format": fmt, "quant": quant,
               "adapter": adapter, "api_key": "SECRET", "monitor": FakeMonitor()}
    monkeypatch.setattr(local_serve, "serving", fake_serving)
    monkeypatch.setattr(local_llm, "warm", lambda role, transport=None: None)
    return calls


def _no_cache_writes(monkeypatch):
    from toyrec.extract import cache
    monkeypatch.setattr(cache, "put", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cache written")))


# ----------------------------------------------------------------------------------------------- options
def test_reader_conditions_resolve_from_config():
    o = ls.reader_opts("q35_2b", "fs_json")
    assert o == {"backend": "local", "local_model": "q35_2b", "format": "gguf", "quant": "q4_k_m",
                 "prompt": "guide_v3_fs4", "constrained": True, "adapter": None}
    assert ls.reader_opts("q35_4b", "lora")["adapter"] == "extractor_lora_r6_q35_4b"
    assert ls.reader_opts("q25_0p5b", "srv")["adapter"] == "extractor_lora_distil_v3"
    assert ls.reader_opts("q35_2b", "fs_mlx")["format"] == "mlx"
    assert ls.reader_opts("baseline", "inproc") == {}


@pytest.mark.parametrize("key,cond,msg", [("q35_2b", "fs_jsn", "unknown reader condition"),
                                          ("q99", "fs_json", "unknown model key"),
                                          ("baseline", "fs_json", "baseline:inproc")])
def test_reader_opts_fail_loudly(key, cond, msg):
    with pytest.raises(SystemExit, match=msg):
        ls.reader_opts(key, cond)


def test_parse_runs_and_baseline_last():
    runs = ls.parse_runs(" baseline:inproc, q35_2b:fs_json ,q35_2b:fs_free")
    assert ls.baseline_last(runs) == [("q35_2b", "fs_json"), ("q35_2b", "fs_free"), ("baseline", "inproc")]
    for bad in ("q35_2b", "q35_2b:fs_json,q35_2b:fs_json", ",,", ":fs_json"):
        with pytest.raises(SystemExit):
            ls.parse_runs(bad)


def test_writer_opts_match_the_protocol():
    assert ls.writer_opts("q35_2b") == {"backend": "local", "local_model": "q35_2b", "format": "gguf",
                                        "quant": "q4_k_m", "prompt": "v2", "nli_mode": "reject"}
    from toyrec.config import load
    assert ls.writer_opts("baseline") == load("explain")["final_small_writer"]
    with pytest.raises(SystemExit, match="--baseline"):
        ls.parse_writers("baseline")
    s = ls.writer_system("q35_2b", ls.writer_opts("q35_2b"))
    assert (s.extractor, s.retriever, s.query_from_form, s.use_avoid, s.relax, s.explainer) == (
        "gold", "hybrid", True, True, True, "slm")


def test_args_validation():
    for argv in (["--role", "writer"], ["--role", "reader"], ["--role", "reader", "--runs", "a:b", "--baseline"],
                 ["--role", "writer", "--writers", "q35_2b", "--runs", "a:b"], ["--role", "reader", "--runs", "a:b",
                                                                                "--limit", "0"]):
        with pytest.raises(SystemExit):
            ls.parse_args(argv)


# ----------------------------------------------------------------------------------------------- dev data
def test_strata_and_limit(dev):
    rows = ls.dev_rows()
    assert [ls.stratum(r) for _, r in rows] == ["distilled", "template", "paraphrased", "distilled", "template",
                                                "paraphrased"]
    assert [i for i, _ in ls.dev_rows(2)] == [0, 1]
    assert ls.row_gold(rows[0][1]) == GOLD


def test_writer_set_is_first_n_leakage_clean_distilled_rows(dev, monkeypatch):
    real = ls.cfg()
    monkeypatch.setattr(ls, "cfg", lambda: {**real, "round6": {"dev": {**real["round6"]["dev"], "writer_requests": 1}}})
    monkeypatch.setattr(ls.leakage, "leaks", lambda text, n=3: {("x",)} if "number 0" in text else set())
    assert [i for i, _ in ls.writer_requests()] == [3]          # row 0 leaks, rows 1/2 are not distilled
    monkeypatch.setattr(ls.leakage, "leaks", lambda text, n=3: {("x",)})
    with pytest.raises(SystemExit, match="leakage-clean"):
        ls.writer_requests()


def test_invalid_gold_label_fails_before_any_model(dev, monkeypatch):
    bad = _row(9, "distilled")
    bad["messages"][2]["content"] = json.dumps({**GOLD, "product_type": "spaceships"})
    ls.check_labels(ls.dev_rows())
    with pytest.raises(SystemExit, match="dev line 9: invalid gold label"):
        ls.check_labels([(9, bad)])
    monkeypatch.setattr(ls, "dev_rows", lambda limit=None: [(9, bad)])
    monkeypatch.setattr(local_serve, "serving", lambda *a, **k: pytest.fail("server started"))
    with pytest.raises(SystemExit, match="invalid gold label"):
        ls.main(["--role", "reader", "--runs", "q35_2b:fs_json"])


def test_stage_dir_keeps_smoke_runs_apart():
    assert ls.stage_dir(None) == ls.STAGE and ls.stage_dir(5) == ls.STAGE / "limit_5"


# ----------------------------------------------------------------------------------------------- reader runs
def _reader_info(**kw):
    return {"slm_tokens_in": 300, "slm_tokens_out": 40, "latency_s": 0.25, "fallback": False, "raw": "{}",
            "backend": "local", "finish_reason": "stop", "thinking_leak": False, **kw}


def test_reader_screen_end_to_end(dev, servers, monkeypatch, capsys):
    _no_cache_writes(monkeypatch)
    seen = []

    def fake_extract(text, opts=None):
        seen.append(opts)
        if "number 1 " in text:                                   # invalid JSON -> rules fallback, not an error
            return PreferenceForm(child_age_years=5.0), _reader_info(fallback=True, finish_reason="length")
        if "number 2 " in text:
            return PreferenceForm(**GOLD), _reader_info(thinking_leak=True)
        return PreferenceForm(**GOLD), _reader_info()
    monkeypatch.setattr(slm, "extract", fake_extract)
    ls.main(["--role", "reader", "--runs", "q35_2b:fs_json,q35_2b:lora"])
    out = ls.STAGE
    assert [(c["key"], c["fmt"], c["quant"], c["adapter"], c["out_dir"]) for c in servers] == [
        ("q35_2b", "gguf", "q4_k_m", None, out), ("q35_2b", "mlx", "4bit", "extractor_lora_r6_q35_2b", out)]
    assert seen[0] == ls.reader_opts("q35_2b", "fs_json")         # warm-up uses the run's options too
    rows = pd.read_csv(out / "reader_rows.csv")
    assert len(rows) == 12 and set(rows["condition"]) == {"fs_json", "lora"}
    assert {"form_age", "form_budget", "form_product_type", "form_avoid", "form_interests_f1",
            "form_exact_hard_fields", "form_field_accuracy", "form_score5", "json_valid", "thinking_leak",
            "latency_s", "tokens_in", "tokens_out", "stratum", "row_index", "error"} <= set(rows.columns)
    r1 = rows[(rows.condition == "fs_json") & (rows.row_index == 1)].iloc[0]
    assert not r1.json_valid and r1.form_budget == 0.0 and r1.stratum == "template"
    s = pd.read_csv(out / "reader_summary.csv")
    assert list(s[s.condition == "fs_json"].stratum) == ["all", "distilled", "paraphrased", "template"]
    a = s[(s.condition == "fs_json") & (s.stratum == "all")].iloc[0]
    six = {"abs": 1e-6}                                           # the summary keeps 6 dp, as run_eval
    assert a.n == 6 and a.json_valid == pytest.approx(5 / 6, **six) and a.thinking_leak == pytest.approx(1 / 6, **six)
    assert a.errors == 0 and a.truncated == pytest.approx(1 / 6, **six) and a.latency_p95_s == pytest.approx(0.25)
    assert a.form_score5_lo <= a.form_score5 <= a.form_score5_hi and a.tokens_in == 300
    t = s[(s.condition == "fs_json") & (s.stratum == "template")].iloc[0]
    assert t.n == 2 and t.json_valid == 0.5
    meta = json.loads((out / "runs" / "reader__q35_2b__fs_json.meta.json").read_text())
    assert "SECRET" not in json.dumps(meta) and meta["n_rows"] == 6 and meta["model_id"].startswith("local:gguf")
    assert meta["cooldown"] == {"first": True}
    assert "fs_json" in capsys.readouterr().out


def test_runs_append_across_invocations_and_skip_done(dev, servers, monkeypatch):
    monkeypatch.setattr(slm, "extract", lambda text, opts=None: (PreferenceForm(**GOLD), _reader_info()))
    ls.main(["--role", "reader", "--runs", "q35_2b:fs_json"])
    ls.main(["--role", "reader", "--runs", "q35_4b:fs_free"])
    assert set(pd.read_csv(ls.STAGE / "reader_rows.csv")["key"]) == {"q35_2b", "q35_4b"}
    n = len(servers)
    ls.main(["--role", "reader", "--runs", "q35_2b:fs_json,q35_4b:fs_free", "--skip-done"])
    assert len(servers) == n                                      # both done: nothing started
    ls.main(["--role", "reader", "--runs", "q35_2b:fs_json", "--limit", "2"])
    assert len(pd.read_csv(ls.STAGE / "limit_2" / "reader_rows.csv")) == 2
    assert len(pd.read_csv(ls.STAGE / "reader_rows.csv")) == 12  # the smoke run never touches the full screen


def test_strict_stop_on_infrastructure_error(dev, servers, monkeypatch):
    def fake_extract(text, opts=None):
        if "number 3 " in text:
            return PreferenceForm(), _reader_info(fallback=True, error="reader server request failed (ReadTimeout)")
        return PreferenceForm(**GOLD), _reader_info()
    monkeypatch.setattr(slm, "extract", fake_extract)
    with pytest.raises(SystemExit, match="ReadTimeout"):
        ls.main(["--role", "reader", "--runs", "q35_2b:fs_json,q35_4b:fs_json"])
    assert len(servers) == 1                                      # the second run never started
    assert not (ls.STAGE / "runs" / "reader__q35_2b__fs_json.csv").exists()
    assert len(pd.read_csv(ls.STAGE / "failed" / "reader__q35_2b__fs_json.csv")) == 4
    fail = json.loads((ls.STAGE / "failures.jsonl").read_text().splitlines()[-1])
    assert fail["key"] == "q35_2b" and fail["rows_done"] == 4 and "ReadTimeout" in fail["error"]


def test_strict_stop_on_warm_up_error_and_serving_failure(dev, servers, monkeypatch):
    monkeypatch.setattr(slm, "extract", lambda text, opts=None: (PreferenceForm(), _reader_info(fallback=True,
                                                                                              error="no server")))
    with pytest.raises(SystemExit, match="warm-up failed"):
        ls.main(["--role", "reader", "--runs", "q35_2b:fs_json"])

    @contextmanager
    def refuse(*a, **k):
        raise local_llm.LocalFailure("pre-flight failed: power (AC=False)")
        yield
    monkeypatch.setattr(local_serve, "serving", refuse)
    with pytest.raises(SystemExit, match="pre-flight failed"):
        ls.main(["--role", "reader", "--runs", "q35_2b:fs_json"])


def test_monitor_abort_stops_the_run(dev, servers, monkeypatch):
    monkeypatch.setattr(slm, "extract", lambda text, opts=None: (PreferenceForm(**GOLD), _reader_info()))
    monkeypatch.setattr(FakeMonitor, "aborted", "swap grew by 2.1 GB")
    with pytest.raises(SystemExit, match="monitor abort: swap grew"):
        ls.main(["--role", "reader", "--runs", "q35_2b:fs_json"])


def test_inprocess_baseline_has_preflight_and_monitor(dev, monkeypatch):
    started = []

    class Mon(FakeMonitor):
        def __init__(self, run_id, pid=None, out_dir=None, interval=1.0):
            started.append(run_id)

        def start(self):
            pass

        def stop(self):
            pass
    monkeypatch.setattr(local_monitor, "Monitor", Mon)
    monkeypatch.setattr(local_monitor, "preflight", lambda **kw: (True, []))
    monkeypatch.setattr(local_serve, "serving", lambda *a, **k: pytest.fail("no server for the baseline"))
    monkeypatch.setattr(slm, "extract", lambda text, opts=None: (PreferenceForm(**GOLD),
                                                                 {**_reader_info(), "finish_reason": None}))
    ls.main(["--role", "reader", "--runs", "baseline:inproc", "--limit", "3"])
    out = ls.STAGE / "limit_3"
    assert started and json.loads((out / "resources.jsonl").read_text())["runtime"] == "mlx_inprocess"
    s = pd.read_csv(out / "reader_summary.csv")
    assert s.iloc[0]["key"] == "baseline" and pd.isna(s.iloc[0]["truncated"])
    monkeypatch.setattr(local_monitor, "preflight", lambda **kw: (False, [{"check": "power", "ok": False,
                                                                          "detail": "AC=False"}]))
    with pytest.raises(SystemExit, match="pre-flight failed: power"):
        ls.main(["--role", "reader", "--runs", "baseline:inproc", "--limit", "3"])
    monkeypatch.setattr(local_llm, "abort_reason", lambda: "swap grew")
    with pytest.raises(SystemExit, match="ABORT marker"):
        ls.main(["--role", "reader", "--runs", "baseline:inproc", "--limit", "3"])


# ----------------------------------------------------------------------------------------------- writer runs
def test_gate_flags():
    assert ls.gate_flags("text", []) == {"generated": True, "rule_ok": True, "constraint_ok": 1.0, "nli_ok": 1.0}
    f = ls.gate_flags("text", ["number not in evidence: 7"])
    assert not f["rule_ok"] and pd.isna(f["constraint_ok"]) and pd.isna(f["nli_ok"])
    f = ls.gate_flags("text", ["unsupported small_parts claim"])
    assert f["rule_ok"] and f["constraint_ok"] == 0.0 and pd.isna(f["nli_ok"])
    f = ls.gate_flags("text", ["not entailed: It is great for"])
    assert f["rule_ok"] and f["constraint_ok"] == 1.0 and f["nli_ok"] == 0.0
    f = ls.gate_flags("", ["generation failed"])
    assert not f["generated"] and not f["rule_ok"]
    assert pd.isna(ls.gate_flags("text", [], nli_on=False)["nli_ok"])
    from toyrec.explain import writer
    assert all(ls.GATE_CONSTRAINT.match(f"unsupported {k} claim") for k in writer.CONSTRAINT_CLAIMS)
    assert ls.citations("Sturdy [R1], loved [R2, R3]. Again [R1].") == 4 and ls.citations("") == 0


def _expl(source, model_text, problems, **kw):
    return {"source": source, "model_text": model_text, "problems": problems, "latency_s": 0.4, "text": "shown",
            "evidence": [], "facts": {}, "slm_tokens_in": 500, "slm_tokens_out": 60, "finish_reason": "stop", **kw}


def test_writer_screen_end_to_end(dev, servers, monkeypatch):
    monkeypatch.setattr(ls, "writer_requests", lambda limit=None: [(0, _row(0, "distilled")), (3, _row(3, "distilled"))])
    monkeypatch.setattr(pipeline, "warm_up", lambda system: None)
    systems = []
    ok = "This train set fits your five year old well and reviewers call it sturdy [R1]."

    def fake_recommend(text, system, k=None, gold=None, use_cache=True):
        systems.append((system, gold))
        ex = {"A1": _expl("slm", ok, []),
              "A2": _expl("template_fallback(slm)", ok, ["unsupported batteries claim"]),
              "A3": _expl("template_fallback(slm)", "Too short", ["no review citation", "too short"],
                          finish_reason="length")}
        return pipeline.Result(form=PreferenceForm(**gold), ranked=list(ex), timings={"explain_s": 2.0 if "number 0" in text
                                                                                      else 4.0}, explanations=ex)
    monkeypatch.setattr(pipeline, "recommend", fake_recommend)
    ls.main(["--role", "writer", "--writers", "q35_2b"])
    assert servers[0]["role"] == "writer" and (servers[0]["fmt"], servers[0]["quant"]) == ("gguf", "q4_k_m")
    assert systems[0][0].writer_opts["local_model"] == "q35_2b" and systems[1][1] == GOLD   # [0] is the warm-up
    rows = pd.read_csv(ls.STAGE / "writer_rows.csv")
    assert len(rows) == 6 and list(rows["rank"][:3]) == [1, 2, 3]
    assert list(rows["shown_model"][:3]) == [True, False, False] and list(rows["n_citations"][:3]) == [1, 1, 0]
    s = pd.read_csv(ls.STAGE / "writer_summary.csv").iloc[0]
    assert s.n_requests == 2 and s.n_expl == 6 and s.shown_share == pytest.approx(1 / 3)
    assert s.rule_pass == pytest.approx(2 / 3) and s.constraint_pass == pytest.approx(0.5) and s.nli_pass == 1.0
    assert s.truncated == pytest.approx(1 / 3) and s.explain_p50_s == pytest.approx(3.0)
    assert s.rule_pass * s.constraint_pass * s.nli_pass == pytest.approx(s.shown_share, abs=1e-6)
    assert s.words_mean == pytest.approx((len(ok.split()) * 2 + 2) / 3)
    docs = [json.loads(x) for x in (ls.STAGE / "runs" / "writer__q35_2b.jsonl").read_text().splitlines()]
    assert [d["request_index"] for d in docs] == [0, 3] and docs[0]["explanations"]["A1"]["model_text"] == ok
    meta = json.loads((ls.STAGE / "runs" / "writer__q35_2b.meta.json").read_text())
    assert meta["system"]["extractor"] == "gold" and "SECRET" not in json.dumps(meta)


def test_writer_strict_stop_on_explanation_error(dev, servers, monkeypatch):
    monkeypatch.setattr(ls, "writer_requests", lambda limit=None: [(0, _row(0, "distilled")), (3, _row(3, "distilled"))])
    monkeypatch.setattr(pipeline, "warm_up", lambda system: None)
    calls = []

    def fake_recommend(text, system, k=None, gold=None, use_cache=True):
        calls.append(text)
        bad = len(calls) == 3                                      # warm-up, request 0, then request 3 fails
        ex = {"A1": _expl("template_fallback(slm)" if bad else "slm", "" if bad else "fine text here [R1] ok ok",
                          ["generation failed"] if bad else [], **({"error": "writer server returned HTTP 500"} if bad else {}))}
        return pipeline.Result(form=PreferenceForm(), ranked=["A1"], timings={"explain_s": 1.0}, explanations=ex)
    monkeypatch.setattr(pipeline, "recommend", fake_recommend)
    with pytest.raises(SystemExit, match="HTTP 500"):
        ls.main(["--role", "writer", "--writers", "q35_2b"])
    assert len(pd.read_csv(ls.STAGE / "failed" / "writer__q35_2b.csv")) == 2
    assert not (ls.STAGE / "writer_rows.csv").exists()


# ----------------------------------------------------------------------------------------------- cool-down, import
def test_cooldown(monkeypatch):
    cd = {"between_models_s": 120, "start_below_c": 70, "max_wait_s": 600, "after_training_s": 600}
    monkeypatch.setattr(ls, "cfg", lambda: {"safety": {"cooldown": cd}})
    t = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        t[0] += s
    clock = lambda: t[0]  # noqa: E731
    r = ls.cooldown(True, read_temp=lambda: 60.0, sleep=sleep, clock=clock)
    assert sleeps == [] and r["below_start_c"] and r["start_temp_c"] == 60.0
    r = ls.cooldown(False, read_temp=lambda: None, sleep=sleep, clock=clock)     # no macmon: only the fixed pause
    assert sleeps == [120] and r["below_start_c"] and not r["macmon"]
    temps = iter([80.0, 75.0, 65.0])
    sleeps.clear()
    r = ls.cooldown(True, read_temp=lambda: next(temps), sleep=sleep, clock=clock)
    assert sleeps == [15, 15] and r["start_temp_c"] == 65.0 and r["waited_s"] == 30
    sleeps.clear()
    r = ls.cooldown(True, read_temp=lambda: 90.0, sleep=sleep, clock=clock)      # never cools: give up at max_wait_s
    assert sum(sleeps) == 600 and not r["below_start_c"]


def test_temp_from_one_macmon_sample(monkeypatch):
    monkeypatch.setattr(ls.shutil, "which", lambda name: None)
    assert ls.temp_c() is None
    monkeypatch.setattr(ls.shutil, "which", lambda name: "/usr/bin/macmon")
    calls = []
    sample = json.dumps({"temp": {"cpu_temp_avg": 61.5, "gpu_temp_avg": 58.0}, "cpu_power": 3.0})
    monkeypatch.setattr(local_monitor, "sh", lambda *cmd, timeout=10: calls.append(cmd) or f"noise\n{sample}\n")
    assert ls.temp_c() == 61.5 and calls == [("macmon", "pipe", "-s", "1", "-i", "500")]
    monkeypatch.setattr(local_monitor, "sh", lambda *cmd, timeout=10: "")
    assert ls.temp_c() is None


def test_dry_run_starts_nothing(dev, monkeypatch, capsys):
    monkeypatch.setattr(local_serve, "serving", lambda *a, **k: pytest.fail("server started in a dry run"))
    monkeypatch.setattr(local_serve, "need_gb", lambda *a, **k: (2.3, 5.0))
    monkeypatch.setattr(local_serve, "model_files", lambda *a, **k: (Path("x"), 1.0, {}))
    ls.main(["--role", "reader", "--runs", "baseline:inproc,q35_2b:fs_json", "--dry-run"])
    out = capsys.readouterr().out
    assert out.index("q35_2b:fs_json") < out.index("baseline:inproc") and "nothing was started" in out
    assert "estimate 2.3 GB / budget 5.0 GB" in out and not ls.STAGE.exists()


def test_importable_without_heavy_runtimes():
    # a finder that refuses these packages, as on CI where they are not installed (a None entry in sys.modules would
    # also break scipy's array-API probe, which looks torch up in sys.modules)
    code = ("import sys, importlib.abc\nBLOCK = {'mlx', 'mlx_lm', 'torch', 'psutil', 'huggingface_hub', "
            "'sentence_transformers'}\nclass Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in BLOCK:\n            raise ModuleNotFoundError(name)\n"
            "sys.meta_path.insert(0, Block())\nimport importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('ls', {str(SCRIPT)!r})\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "mod.parse_args(['--role', 'writer', '--baseline'])\nprint('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr

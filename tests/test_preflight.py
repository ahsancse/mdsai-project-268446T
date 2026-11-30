"""Hardware-safety guard (round 6): the local_monitor parsers on fixture strings in the format the macOS tools print,
the memory arithmetic, pre-flight decisions on synthetic snapshots, and the run-time monitor's abort rules and
summary (system commands faked; no tool is run, nothing is started)."""
import io
import json
import time
from types import SimpleNamespace

import pytest

from toyrec import local_monitor
from toyrec.local_monitor import GB

SF = local_monitor.cfg()["safety"]

PMSET_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=12345678)\t91%; charging; 0:30 remaining present: true
"""
PMSET_AC_FULL = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=12345678)\t100%; charged; 0:00 remaining present: true
"""
PMSET_BATTERY = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=12345678)\t64%; discharging; 4:12 remaining present: true
"""
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    65536.
Pages active:                                 285873.
Pages inactive:                               131072.
Pages speculative:                             32768.
Pages throttled:                                   0.
Pages wired down:                             262144.
Pages purgeable:                               16384.
"Translation faults":                    21424223796.
Pages copy-on-write:                       331037007.
Pages zero filled:                       13244634381.
Pages reactivated:                        5300542740.
Pages purged:                              828334574.
File-backed pages:                            140071.
Anonymous pages:                              429617.
Pages stored in compressor:                   912345.
Pages occupied by compressor:                 301234.
Decompressions:                           1234567890.
Compressions:                             2345678901.
Pageins:                                   123456789.
Pageouts:                                    1234567.
Swapins:                                    12345678.
Swapouts:                                   23456789.
"""
SWAP_M = "vm.swapusage: total = 12288.00M  used = 11313.88M  free = 974.12M  (encrypted)\n"
SWAP_G = "vm.swapusage: total = 2.00G  used = 1.25G  free = 0.75G  (encrypted)\n"
SWAP_NONE = "vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)\n"
PMSET_SETTINGS = """System-wide power settings:
Currently in use:
 standby              1
 Sleep On Power Button 1
 hibernatefile        /var/vm/sleepimage
 powernap             1
 networkoversleep     0
 disksleep            10
 sleep                1 (sleep prevented by powerd, coreaudiod)
 hibernatemode        3
 ttyskeepawake        1
 displaysleep         10
 tcpkeepalive         1
 lowpowermode         {lp}
 womp                 1
"""
THERM_NONE = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""
THERM_FULL_SPEED = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
2026-01-01 10:15:02 +0530 CPU Power notify
\tCPU_Scheduler_Limit \t= 100
\tCPU_Available_CPUs \t= 12
\tCPU_Speed_Limit \t= 100
"""
THERM_THROTTLED = THERM_FULL_SPEED.replace("CPU_Speed_Limit \t= 100", "CPU_Speed_Limit \t= 72")
THERM_THERMAL_WARNING = """Thermal Warning Level = 2
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""
THERM_PERFORMANCE_WARNING = """Note: No thermal warning level has been recorded
Performance Warning Level = 1
Note: No CPU power status has been recorded
"""
IOREG = """+-o AppleSmartBattery  <class AppleSmartBattery, id 0x100000abc, registered, matched, active, busy 0 (0 ms), retain 8>
    {{
      "PostChargeWaitSeconds" = 120
      "VirtualTemperature" = 3900
      "Temperature" = {t}
      "DesignCapacity" = 6075
      "CycleCount" = 87
    }}
"""
MACMON = ('{"all_power":17.488251,"ane_power":0.0,"battery_charging":true,"battery_percent":91,"battery_plugged":true,'
          '"chip_power":17.488251,"cpu_power":15.049959,"ecpu_usage":[1344,0.072085],"gpu_mem_alloc":25198280704,'
          '"gpu_mem_in_use":3221225472,"gpu_power":0.012901,"gpu_ram_power":0.0,"gpu_usage":[338,0.00795],'
          '"media_power":null,"memory":{"pressure_level":1,"ram_total":25769803776,"ram_usage":22220488704,'
          '"swap_total":12884901888,"swap_usage":12096897024},"pcpu_usage":[4608,0.477687],"ram_power":0.905113,'
          '"sys_power":31.08453,"temp":{"cpu_temp_avg":64.930145,"gpu_temp_avg":60.63393},'
          '"timestamp":"2026-01-01T06:26:12.655507+00:00"}\n')


# ------------------------------------------------------------------------------------------------ parsers
@pytest.mark.parametrize("text, expected", [
    (PMSET_AC, {"ac": True, "battery_pct": 91, "charging": True}),
    (PMSET_AC_FULL, {"ac": True, "battery_pct": 100, "charging": False}),
    (PMSET_BATTERY, {"ac": False, "battery_pct": 64, "charging": False}),
    ("", {"ac": False, "battery_pct": None, "charging": False}),          # no pmset: never reads as AC power
], ids=["ac_charging", "ac_charged", "battery", "missing"])
def test_parse_pmset_batt(text, expected):
    assert local_monitor.parse_pmset_batt(text) == expected


def test_parse_vm_stat_uses_the_reported_page_size():
    m = local_monitor.parse_vm_stat(VM_STAT)                        # 65536 pages x 16 KiB = 1 GiB
    assert m["free_gb"] == pytest.approx(1.0) and m["inactive_gb"] == pytest.approx(2.0)
    assert m["available_gb"] == pytest.approx(1.0 + 2.0 + 0.5 + 0.25)  # free + inactive + speculative + purgeable
    assert m["wired_gb"] == pytest.approx(4.0)
    small = VM_STAT.replace("page size of 16384 bytes", "page size of 4096 bytes")
    assert local_monitor.parse_vm_stat(small)["wired_gb"] == pytest.approx(1.0)
    assert local_monitor.parse_vm_stat("") == {"free_gb": 0.0, "inactive_gb": 0.0, "available_gb": 0.0, "wired_gb": 0.0}


@pytest.mark.parametrize("text, total, used", [
    (SWAP_M, 12.0, 11313.88 / 1024), (SWAP_G, 2.0, 1.25), (SWAP_NONE, 0.0, 0.0), ("", 0.0, 0.0),
], ids=["megabytes", "gigabytes", "no_swap", "missing"])
def test_parse_swapusage(text, total, used):
    assert local_monitor.parse_swapusage(text) == {"total_gb": pytest.approx(total), "used_gb": pytest.approx(used)}


def test_parse_lowpower():
    assert local_monitor.parse_lowpower(PMSET_SETTINGS.format(lp=1)) is True
    assert local_monitor.parse_lowpower(PMSET_SETTINGS.format(lp=0)) is False
    assert local_monitor.parse_lowpower("") is False


@pytest.mark.parametrize("text, warning", [
    (THERM_NONE, False), (THERM_FULL_SPEED, False), (THERM_THROTTLED, True), (THERM_THERMAL_WARNING, True),
    (THERM_PERFORMANCE_WARNING, True), ("", False),
], ids=["none_recorded", "full_speed", "speed_limited", "thermal_level", "performance_level", "missing"])
def test_parse_thermal_warning(text, warning):
    assert local_monitor.parse_thermal_warning(text) is warning


@pytest.mark.parametrize("raw, celsius", [
    ("3122", 31.22),                     # 1/100 degree C (Apple silicon); VirtualTemperature (39.0 C) is not read
    ("30422", 304.22 - 273.15),          # 1/100 kelvin
], ids=["centi_celsius", "centi_kelvin"])
def test_parse_battery_temp(raw, celsius):
    assert local_monitor.parse_battery_temp_c(IOREG.format(t=raw)) == pytest.approx(celsius)


def test_parse_battery_temp_missing():
    assert local_monitor.parse_battery_temp_c("") is None
    assert local_monitor.parse_battery_temp_c('      "VirtualTemperature" = 3900\n') is None


def test_parse_macmon_pipe_sample():
    m = local_monitor.parse_macmon(MACMON)
    expected = {"cpu_temp_c": pytest.approx(64.930145), "gpu_temp_c": pytest.approx(60.63393),
                "cpu_w": pytest.approx(15.049959), "gpu_w": pytest.approx(0.012901), "ane_w": 0.0,
                "sys_w": pytest.approx(31.08453), "gpu_usage": pytest.approx(0.00795), "gpu_mem_gb": 3.0,
                "plugged": True}
    assert {k: m.get(k) for k in expected} == expected
    assert None not in m.values()                                     # null fields (media_power) are dropped


def test_parse_macmon_older_fields_and_bad_lines():
    older = json.loads(MACMON)
    del older["sys_power"], older["gpu_mem_in_use"], older["temp"]
    m = local_monitor.parse_macmon(json.dumps(older))
    assert m["sys_w"] == pytest.approx(17.488251)                   # all_power when sys_power is missing
    assert not {"gpu_mem_gb", "cpu_temp_c", "gpu_temp_c"} & m.keys()
    assert local_monitor.parse_macmon("macmon: permission denied") == {}


# ------------------------------------------------------------------------------------------------ memory arithmetic
def test_kv_cache_gb():
    assert local_monitor.kv_cache_gb(28, 8, 128, 2048) == pytest.approx(0.21875)   # 2 x 28 x 8 x 128 x 2048 x 2 bytes
    assert local_monitor.kv_cache_gb(6, 2, 256, 8192, bytes_per=1) == pytest.approx(2 * 6 * 2 * 256 * 8192 / GB)
    assert local_monitor.kv_cache_gb(28, 8, 128, 8192) == pytest.approx(4 * local_monitor.kv_cache_gb(28, 8, 128, 2048))
    assert local_monitor.kv_cache_gb(0, 8, 128, 8192) == 0           # layers without a KV cache cost nothing


def test_estimate_gb():
    assert local_monitor.estimate_gb(1.2, 0.5) == pytest.approx(1.2 + 0.5 + SF["overhead_gb"])
    assert local_monitor.estimate_gb(1.2, 0.5, overhead_gb=0.0) == pytest.approx(1.7)


# ------------------------------------------------------------------------------------------------ preflight
def snap(**over) -> dict:
    """A snapshot that passes every check (AC power, no swap, normal pressure, plenty of memory and disk)."""
    s = {"power": {"ac": True, "battery_pct": 91, "charging": True}, "lowpower": False, "thermal_warning": False,
         "memory": {"free_gb": 10.0, "inactive_gb": 10.0, "available_gb": 30.0, "wired_gb": 3.0},
         "swap": {"total_gb": 0.0, "used_gb": 0.0}, "pressure_level": 1, "wired_limit_mb": 0,
         "disk_free_gb": SF["min_disk_free_gb"] + 100.0, "battery_temp_c": 31.2}
    return {**s, **over}


def failed(result) -> list[str]:
    ok, checks = result
    bad = [c["check"] for c in checks if not c["ok"]]
    assert ok is (not bad)
    return bad


def test_preflight_all_pass():
    ok, checks = local_monitor.preflight(need_gb=3.1, budget_gb=5.0, snap=snap())
    assert ok and all(c["ok"] for c in checks) and all(c["detail"] for c in checks)
    assert {"power", "low power mode off", "no thermal warning", "GPU wired limit untouched", "swap",
            "memory pressure normal", "memory available", "within budget", "disk"} <= {c["check"] for c in checks}
    names = [c["check"] for c in local_monitor.preflight(snap=snap())[1]]   # no model: no memory or budget check
    assert "memory available" not in names and "within budget" not in names


@pytest.mark.parametrize("over, check", [
    ({"power": {"ac": False, "battery_pct": SF["battery_grace"]["min_battery_pct"] - 5, "charging": False}}, "power"),   # on battery, below the grace level
    ({"power": {"ac": True, "battery_pct": SF["min_battery_pct"] - 1, "charging": True}}, "power"),
    ({"power": {"ac": True, "battery_pct": None, "charging": False}}, "power"),              # level unknown
    ({"lowpower": True}, "low power mode off"),
    ({"thermal_warning": True}, "no thermal warning"),
    ({"wired_limit_mb": 20000}, "GPU wired limit untouched"),
    ({"swap": {"total_gb": 12.0, "used_gb": SF["max_swap_preflight_gb"] + 0.5}}, "swap"),
    ({"pressure_level": 2}, "memory pressure normal"),
    ({"pressure_level": 4}, "memory pressure normal"),
    ({"disk_free_gb": SF["min_disk_free_gb"] - 1.0}, "disk"),
], ids=["on_battery", "battery_low", "battery_unknown", "low_power_mode", "thermal_warning", "wired_limit_raised",
        "swap_too_high", "pressure_warn", "pressure_critical", "disk_full"])
def test_preflight_fails_on_one_bad_reading(over, check):
    assert failed(local_monitor.preflight(need_gb=3.1, budget_gb=5.0, snap=snap(**over))) == [check]


def test_preflight_swap_limit_is_inclusive():
    swap = {"total_gb": 12.0, "used_gb": float(SF["max_swap_preflight_gb"])}
    assert failed(local_monitor.preflight(snap=snap(swap=swap))) == []


def test_preflight_needs_the_model_plus_a_reserve_in_free_memory():
    need = 3.1
    enough = snap(memory={"free_gb": 1.0, "inactive_gb": 1.0, "available_gb": need + SF["reserve_after_load_gb"],
                          "wired_gb": 3.0})
    short = snap(memory={"free_gb": 1.0, "inactive_gb": 1.0, "available_gb": need + SF["reserve_after_load_gb"] - 0.1,
                         "wired_gb": 3.0})
    assert failed(local_monitor.preflight(need_gb=need, budget_gb=5.0, snap=enough)) == []
    assert failed(local_monitor.preflight(need_gb=need, budget_gb=5.0, snap=short)) == ["memory available"]


def test_preflight_budget_exceeded():
    budget = SF["budgets_gb"]["small_server"]
    assert failed(local_monitor.preflight(need_gb=budget + 0.5, budget_gb=budget, snap=snap())) == ["within budget"]
    assert failed(local_monitor.preflight(need_gb=budget, budget_gb=budget, snap=snap())) == []


def test_preflight_port_in_use(monkeypatch):
    monkeypatch.setattr(local_monitor, "port_free", lambda port: port != 8091)
    ok, checks = local_monitor.preflight(port=8091, snap=snap())
    assert failed((ok, checks)) == ["port free"] and checks[-1]["detail"] == "127.0.0.1:8091"
    assert failed(local_monitor.preflight(port=8092, snap=snap())) == []


def _fake_sh(outputs: dict):
    return lambda *cmd, timeout=10: outputs.get(cmd, "")


def test_snapshot_feeds_each_command_to_its_parser(monkeypatch):
    monkeypatch.setattr(local_monitor, "sh", _fake_sh({
        ("vm_stat",): VM_STAT, ("sysctl", "vm.swapusage"): SWAP_G,
        ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "1\n", ("sysctl", "-n", "iogpu.wired_limit_mb"): "0\n",
        ("pmset", "-g", "batt"): PMSET_AC, ("pmset", "-g"): PMSET_SETTINGS.format(lp=0),
        ("pmset", "-g", "therm"): THERM_NONE, ("ioreg", "-rn", "AppleSmartBattery"): IOREG.format(t="3122")}))
    monkeypatch.setattr(local_monitor.shutil, "disk_usage", lambda path: SimpleNamespace(total=1000 * GB, used=800 * GB,
                                                                                        free=200 * GB))
    s = local_monitor.snapshot()
    assert s["power"] == {"ac": True, "battery_pct": 91, "charging": True} and s["lowpower"] is False
    assert s["thermal_warning"] is False and s["memory"]["wired_gb"] == pytest.approx(4.0)
    assert s["swap"]["used_gb"] == pytest.approx(1.25) and s["pressure_level"] == 1 and s["wired_limit_mb"] == 0
    assert s["disk_free_gb"] == pytest.approx(200.0) and s["battery_temp_c"] == pytest.approx(31.22)
    assert failed(local_monitor.preflight(snap=s)) == []


def test_preflight_fails_safe_without_the_macos_tools(monkeypatch):
    monkeypatch.setattr(local_monitor, "sh", _fake_sh({}))                    # e.g. Linux: every command prints nothing
    monkeypatch.setattr(local_monitor.shutil, "disk_usage", lambda path: SimpleNamespace(total=1000 * GB, used=0,
                                                                                        free=1000 * GB))
    assert "power" in failed(local_monitor.preflight(need_gb=3.1, budget_gb=5.0))


# ------------------------------------------------------------------------------------------------ run-time monitor
AB = SF["abort"]


def _vm_stat(wired_gb: float) -> str:
    return VM_STAT.replace("262144.", f"{int(wired_gb * GB / 16384)}.")


@pytest.mark.parametrize("outputs, reason", [
    ({("pmset", "-g", "batt"): PMSET_BATTERY.replace("64%", f"{SF['battery_grace']['min_battery_pct'] - 4}%")},
     "running on battery at"),                                                 # below the grace level: stops at once
    ({("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): f"{AB['pressure_level']}\n"},
     f"memory pressure level {AB['pressure_level']}"),
    ({("vm_stat",): _vm_stat(AB["wired_gb"])}, f"GPU-wired memory {AB['wired_gb']:.1f} GB"),
    ({("sysctl", "vm.swapusage"): SWAP_G.replace("used = 1.25G", f"used = {1.25 + AB['swap_growth_hard_gb']:.2f}G")},
     f"swap grew by {AB['swap_growth_hard_gb']:.1f} GB"),
    ({("ioreg", "-rn", "AppleSmartBattery"): IOREG.format(t=int((AB["battery_temp_c"] + 1) * 100))},
     f"battery {AB['battery_temp_c'] + 1:.0f} C"),
], ids=["battery", "pressure", "wired", "swap_growth", "battery_temp"])
def test_monitor_aborts_writes_the_marker_and_stops(monkeypatch, tmp_path, outputs, reason):
    marker = tmp_path / "ABORT"
    monkeypatch.setattr(local_monitor, "abort_file", lambda: marker)
    calm = {("pmset", "-g", "batt"): PMSET_AC, ("vm_stat",): VM_STAT, ("sysctl", "vm.swapusage"): SWAP_G,
            ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "1\n",
            ("ioreg", "-rn", "AppleSmartBattery"): IOREG.format(t="3122")}
    m = local_monitor.Monitor("test_run", pid=None, interval=0.0)
    sh = _fake_sh({**calm, **outputs})

    def guarded_sh(*cmd, timeout=10):                    # never loop forever if the abort rule does not fire
        guarded_sh.n += 1
        if guarded_sh.n > 50:
            m._stop.set()
        return sh(*cmd)
    guarded_sh.n = 0
    monkeypatch.setattr(local_monitor, "sh", guarded_sh)
    m.t0, m.swap0, m._raw = time.time(), 1.25, io.StringIO()     # swap in use when the run started (SWAP_G)
    m._loop()
    assert m.aborted is not None and m.aborted.startswith(reason)
    assert len(m.samples) == 1 and f"test_run: {m.aborted}" in marker.read_text()


def test_monitor_summary():
    m = local_monitor.Monitor("r1")
    assert m.summary() == {"run_id": "r1", "aborted": None}
    m.swap0 = 1.0
    m.samples = [{"t": 0.0, "wired_gb": 3.0, "swap_gb": 1.0, "rss_gb": 2.5, "sys_w": 10.0, "cpu_temp_c": 60.0},
                 {"t": 1.0, "wired_gb": 4.5, "swap_gb": 1.5, "rss_gb": 3.0, "sys_w": 20.0, "cpu_temp_c": 70.0,
                  "gpu_temp_c": 65.0, "battery_temp_c": 31.0},
                 {"t": 2.0, "wired_gb": 4.0, "swap_gb": 1.25, "rss_gb": None, "sys_w": 30.0, "gpu_temp_c": 66.0},
                 {"t": 3.0, "wired_gb": 3.5, "swap_gb": 1.25, "sys_w": 40.0}]
    s = m.summary(n_requests=9, idle_w=5.0)
    assert s["duration_s"] == 3.0 and s["peak_wired_gb"] == 4.5 and s["peak_rss_gb"] == 3.0
    assert s["swap_delta_gb"] == 0.5 and s["max_cpu_temp_c"] == 70.0 and s["max_gpu_temp_c"] == 66.0
    assert s["max_battery_temp_c"] == 31.0 and s["mean_sys_w"] == 25.0 and s["aborted"] is None
    assert s["energy_j"] == 45.0 and s["energy_j_per_request"] == 5.0   # (10-5) + (20-5) + (30-5) J above idle


def test_battery_grace_and_swap_rules():
    from toyrec.local_monitor import battery_reason, swap_reason
    sf = {"require_ac": True, "battery_grace": {"max_minutes": 15, "min_battery_pct": 60}}
    assert battery_reason(None, 100, sf) is None                                   # on AC
    assert battery_reason(1000.0, 95, sf, now=1000.0 + 5 * 60) is None             # 5 minutes on battery: tolerated
    assert "limit 15 min" in battery_reason(1000.0, 95, sf, now=1000.0 + 16 * 60)
    assert "below 60%" in battery_reason(1000.0, 55, sf, now=1000.0 + 60)
    assert battery_reason(1000.0, 95, {"require_ac": True}, now=1001.0) == "running on battery"   # no grace configured
    ab = {"swap_growth_gb": 2, "swap_growth_hard_gb": 5}
    assert swap_reason(2.5, 1, ab) is None                                         # growth under normal pressure
    assert "under memory pressure" in swap_reason(2.5, 2, ab)
    assert swap_reason(5.2, 1, ab) == "swap grew by 5.2 GB"


def test_preflight_allows_a_start_on_battery_within_the_grace_rule():
    ok = {"power": {"ac": False, "battery_pct": SF["battery_grace"]["min_battery_pct"] + 20, "charging": False}}
    assert failed(local_monitor.preflight(need_gb=3.1, budget_gb=5.0, snap=snap(**ok))) == []

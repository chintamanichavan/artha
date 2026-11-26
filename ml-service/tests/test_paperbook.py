"""The paper book's record: decided before the outcome, written once."""

import json

import numpy as np
import pandas as pd
import pytest

import paperbook


def _row(decided, month, net=np.nan, positions=None):
    return {"decided": decided, "month": month, "styles": "momentum+tsmom+value",
            "weights": {"tsmom": 0.5, "momentum": 0.3, "value": 0.2}, "leverage": 1.5,
            "long": 1.2, "short": 1.0, "positions": positions or {"SPY": 0.4, "AAA": -0.2},
            "gross_return": net if np.isnan(net) else net + 0.002, "financing": 0.001,
            "cost_100000": 0.001, "net_100000": net, "net_10000000": net}


@pytest.fixture()
def record(tmp_path, monkeypatch):
    monkeypatch.setattr(paperbook, "DIR", tmp_path / "factors")
    return tmp_path / "factors"


def test_the_live_decision_is_recorded_once_and_past_ones_never(record):
    book = pd.DataFrame([_row("2026-10-30", "202611", net=0.01), _row("2026-11-30", "202612")])
    written = paperbook.step(book, "2026-12-01T12:00:00+00:00", start="2026-10-01")
    assert [p.name for p in written] == ["2026-11-30.json"]           # October was already earned
    d = json.loads((record / "decisions" / "2026-11-30.json").read_text())
    assert d["month"] == "202612" and d["positions"] == {"AAA": -0.2, "SPY": 0.4}
    assert paperbook.step(book, "2026-12-02T12:00:00+00:00", start="2026-10-01") == []


def test_a_recorded_decision_gets_its_result_once_earned(record):
    paperbook.step(pd.DataFrame([_row("2026-11-30", "202612")]), "t0", start="2026-11-01")
    later = pd.DataFrame([_row("2026-11-30", "202612", net=-0.004, positions={"SPY": 0.41, "AAA": -0.2}),
                          _row("2026-12-31", "202701")])
    written = paperbook.step(later, "t1", start="2026-11-01")
    assert sorted(p.name for p in written) == ["2026-12-31.json", "202612.json"]
    r = json.loads((record / "results" / "202612.json").read_text())
    assert r["net_return"] == pytest.approx(-0.004) and r["positions_moved_since"] == pytest.approx(0.01)


def test_nothing_before_the_start(record):
    assert paperbook.step(pd.DataFrame([_row("2026-10-30", "202611")]), "t", start="2026-11-30") == []


def test_a_record_file_is_never_rewritten(tmp_path):
    p = paperbook.write_once(tmp_path / "x.json", {"a": 1})
    with pytest.raises(FileExistsError):
        paperbook.write_once(p, {"a": 2})


def test_gates_keep_each_styles_latest_result_and_its_preset_bar():
    log = [  # newest first, as monitor.experiments returns them
        {"kind": "factor_gate_result", "params": {"style": "bab_sp500"}, "metrics": {"corr": 0.58, "passed": False}},
        {"kind": "factor_gate_result", "params": {"style": "tsmom_etf"}, "metrics": {"corr": 0.748, "passed": True}},
        {"kind": "factor_gate_result", "params": {"style": "tsmom_etf"}, "metrics": {"corr": 0.1, "passed": False}},
        {"kind": "factor_gate_preregistered", "params": {"style": "tsmom_etf"}, "metrics": {"threshold_corr": 0.5}},
        {"kind": "factor_gate_preregistered", "params": {"style": "bab_sp500"}, "metrics": {"threshold_corr": 0.6}},
    ]
    g = paperbook.gates(log)
    assert [(x["style"], x["corr"], x["threshold"], x["passed"]) for x in g] == \
        [("Trend", 0.748, 0.5, True), ("Low beta", 0.58, 0.6, False)]

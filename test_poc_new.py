import pandas as pd
import pytest

import poc_new


def candle(index, volume=10, confirm="1"):
    return [str(index), "100", "102", "99", "101", str(volume), "999", "9999", confirm]


@pytest.fixture(autouse=True)
def prevent_live_requests(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Unexpected live OKX request")

    monkeypatch.setattr(poc_new.subprocess, "run", unexpected_request)


def mock_batches(monkeypatch, *batches):
    responses = iter(batches)
    monkeypatch.setattr(poc_new, "okx_public_get", lambda path, params: next(responses, []))


def test_trigger_uses_five_prior_completed_candles(monkeypatch):
    history = [candle(index) for index in range(1, 6)]
    mock_batches(monkeypatch, [candle(7, 1000, "0"), candle(6, 31), *reversed(history)])
    trigger = poc_new.find_latest_trigger("TEST-USDT-SWAP")
    assert trigger["ts"] == 6
    assert trigger["vol_ma"] == 10
    assert trigger["vol"] == 31


@pytest.mark.parametrize("history_count, volume", [(4, 100), (5, 29), (5, 30)])
def test_trigger_requires_complete_history_and_exceeds_threshold(monkeypatch, history_count, volume):
    mock_batches(monkeypatch, [candle(10, volume), *[candle(i) for i in range(history_count)]])
    assert poc_new.find_latest_trigger("TEST-USDT-SWAP") is None


def test_one_minute_data_excludes_unconfirmed_latest_candle(monkeypatch):
    mock_batches(monkeypatch, [candle(3, 99, "0"), candle(2, 12), candle(1)])
    data = poc_new.fetch_1m_data_since("TEST-USDT-SWAP", 1)
    assert data["ts"].tolist() == [1, 2]
    assert data["confirm"].tolist() == ["1", "1"]
    assert data.iloc[-1][["vol", "volCcy", "volCcyQuote"]].tolist() == [12, 999, 9999]


def test_approximate_poc_is_deterministic():
    data = pd.DataFrame({"low": [100, 103], "high": [101, 104], "vol": [20, 100]})
    expected = 100 + 111.5 * (4 / 149)
    assert poc_new.compute_approximate_poc(data) == pytest.approx(expected)
    assert 100 <= expected <= 104


def test_poc_handles_empty_invalid_and_flat_data():
    assert poc_new.compute_approximate_poc(pd.DataFrame()) is None
    data = pd.DataFrame({
        "low": [5, 4, 20, None, 0],
        "high": [5, 3, 21, 8, 1],
        "vol": [1, 1, 0, 3, -2],
    })
    assert poc_new.compute_approximate_poc(data) == 5


@pytest.mark.parametrize("close, direction", [(101, "UP_CANDLE"), (99, "DOWN_CANDLE"), (100, "DOJI")])
def test_ignition_candle_direction(close, direction):
    assert poc_new.ignition_candle_direction(100, close) == direction

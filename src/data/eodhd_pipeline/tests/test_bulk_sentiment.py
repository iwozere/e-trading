"""Tests for other exchanges, whole-exchange days (bulk) and the news-sentiment download."""

from __future__ import annotations

import gzip
import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from src.data.eodhd_pipeline import cli, config
from src.data.eodhd_pipeline.build import build_store
from src.data.eodhd_pipeline.bulk import bulk_path, fetch_bulk, load_bulk, saved_days, security_frames, weekdays
from src.data.eodhd_pipeline.download import download_histories, load_progress, read_history
from src.data.eodhd_pipeline.sentiment import (
    build_sentiment,
    download_sentiment,
    load_sentiment,
    sentiment_path,
    sentiment_targets,
)
from src.data.eodhd_pipeline.store import EodhdStore
from src.data.eodhd_pipeline.tests.helpers import BARS, DIVIDENDS, SPLITS, FakeEodhd, make_client
from src.data.eodhd_pipeline.universe import build_universe, listing_frame, load_universe

#: Two bulk days after ABC's history (ends 2024-01-09): a 2-for-1 split and a 0.30 dividend on 2024-01-11.
BULK_DAYS: dict[str, dict[str, list[dict[str, Any]]]] = {
    "2024-01-10": {"eod": [{"code": "ABC", "date": "2024-01-10", "open": 55, "high": 57, "low": 54, "close": 56, "adjusted_close": 28, "volume": 900},
                           {"code": "ABC", "date": "2024-01-05", "open": 1, "high": 1, "low": 1, "close": 1, "adjusted_close": 1, "volume": 1},
                           {"code": "OTHER", "date": "2024-01-10", "open": 5, "high": 5, "low": 5, "close": 5, "adjusted_close": 5, "volume": 5}],
                   "splits": [], "dividends": []},
    "2024-01-11": {"eod": [{"code": "ABC", "date": "2024-01-11", "open": 28, "high": 29, "low": 27, "close": 28.5, "adjusted_close": 28.5, "volume": 1800}],
                   "splits": [{"code": "ABC", "exchange": "US", "date": "2024-01-11", "split": "2.000000/1.000000"}],
                   "dividends": [{"code": "ABC", "exchange": "US", "date": "2024-01-11", "dividend": "0.30", "currency": "USD", "unadjustedValue": "0.30"}]},
}
SENTIMENT = {"ABC.US": [{"date": "2024-01-03", "count": 2, "normalized": 0.5}, {"date": "2024-01-02", "count": 1, "normalized": -0.25}],
             "ABC.SW": [{"date": "2024-01-03", "count": 4, "normalized": 0.9}]}


class FakeWide(FakeEodhd):
    """``FakeEodhd`` plus bulk days, sentiment and a second exchange (SW) with the same symbols in CHF."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "eod-bulk-last-day" in path or path.endswith("/sentiments"):
            if path.endswith("/user") is False:
                self.requests.append(path)
            if self.quota_after is not None and len(self.requests) > self.quota_after:
                return httpx.Response(402, text="limit")
            if path.endswith("/sentiments"):
                names = request.url.params["s"].split(",")
                return httpx.Response(200, json={name: SENTIMENT[name] for name in names if name in SENTIMENT} or [])
            day = BULK_DAYS.get(request.url.params["date"], {"eod": [], "splits": [], "dividends": []})
            return httpx.Response(200, json=day[request.url.params.get("type", "eod")])
        if "exchange-symbol-list/SW" in path:
            response = super().__call__(request)
            return httpx.Response(200, json=[{**row, "Exchange": "SW", "Currency": "CHF"} for row in response.json()])
        if path.endswith(".SW"):
            kind, symbol = path.split("/")[-2], path.rsplit("/", 1)[-1].removesuffix(".SW")
            self.requests.append(path)
            if symbol not in BARS:
                return httpx.Response(404)
            if kind == "div":
                return httpx.Response(200, json=[{**row, "currency": "CHF"} for row in DIVIDENDS[symbol]])
            return httpx.Response(200, json=BARS[symbol] if kind == "eod" else SPLITS[symbol])
        return super().__call__(request)


def _us_root(root: Path) -> pd.DataFrame:
    universe = build_universe(make_client(FakeWide()), root)
    download_histories(make_client(FakeWide()), root, universe)
    return universe


def test_other_exchange_universe_download_and_currency(tmp_path: Path):
    fake = FakeWide()
    universe = build_universe(make_client(fake), tmp_path, exchanges=None, exchange="SW")
    assert fake.requests[:2] == ["/api/exchange-symbol-list/SW", "/api/exchange-symbol-list/SW"]
    assert set(universe["api_exchange"]) == {"SW"} and "ABC" in set(universe["eodhd_code"])
    fetched = FakeWide()
    download_histories(make_client(fetched), tmp_path, universe)
    assert "/api/eod/ABC.SW" in fetched.requests and "/api/div/ABC.SW" in fetched.requests
    info = build_store(tmp_path)
    assert info["dividends"] == 1  # the CHF dividend is kept for a CHF listing
    assert listing_frame(pd.DataFrame(), pd.DataFrame()).columns.tolist()[-1] == "api_exchange"


def test_old_universe_files_read_as_us(tmp_path: Path):
    universe = build_universe(make_client(FakeWide()), tmp_path).drop(columns="api_exchange")
    universe.to_parquet(tmp_path / config.UNIVERSE_FILE, index=False)
    assert set(load_universe(tmp_path)["api_exchange"]) == {"US"}


def test_fetch_bulk_saves_days_skips_saved_and_counts_calls(tmp_path: Path):
    assert weekdays(date(2024, 1, 12), date(2024, 1, 15)) == [date(2024, 1, 12), date(2024, 1, 15)]
    fake = FakeWide()
    client = make_client(fake)
    summary = fetch_bulk(client, tmp_path, "US", date(2024, 1, 10), date(2024, 1, 11))
    assert summary.fetched == [date(2024, 1, 10), date(2024, 1, 11)] and summary.calls == 600 and summary.stop_reason is None
    assert len(fake.requests) == 6 and bulk_path(tmp_path, "US", date(2024, 1, 10)).exists()
    assert saved_days(tmp_path, "US") == [date(2024, 1, 10), date(2024, 1, 11)] and saved_days(tmp_path, "SW") == []
    again = fetch_bulk(make_client(FakeWide()), tmp_path, "US", date(2024, 1, 10), date(2024, 1, 12))
    assert again.skipped == 2 and again.fetched == [date(2024, 1, 12)]
    rows = load_bulk(tmp_path, "US")
    assert len(rows["ABC"]["eod"]) == 3 and len(rows["ABC"]["splits"]) == 1 and "OTHER" in rows


def test_fetch_bulk_stops_on_budget_and_quota(tmp_path: Path):
    capped = fetch_bulk(make_client(FakeWide()), tmp_path, "US", date(2024, 1, 10), date(2024, 1, 11), max_calls=400)
    assert capped.fetched == [date(2024, 1, 10)] and capped.stop_reason == "budget"
    quota = fetch_bulk(make_client(FakeWide(quota_after=1)), tmp_path, "US", date(2024, 1, 11), date(2024, 1, 11))
    assert quota.stop_reason == "quota" and quota.fetched == [] and not bulk_path(tmp_path, "US", date(2024, 1, 11)).exists()


def test_security_frames_append_bulk_days_after_the_history():
    payload = {"code": "ABC", "fetched_at": "2024-01-09T22:00:00+00:00", "eod": BARS["ABC"], "splits": SPLITS["ABC"], "dividends": DIVIDENDS["ABC"]}
    bulk = {kind: [row for day in BULK_DAYS.values() for row in day[kind] if row["code"] == "ABC"] for kind in ("eod", "splits", "dividends")}
    bars, splits, dividends = security_frames(payload, bulk)
    assert [d.isoformat() for d in bars["date"]][-3:] == ["2024-01-09", "2024-01-10", "2024-01-11"]
    assert bars["close"].tolist()[-2:] == [56.0, 28.5]
    # history volume is converted with the splits known on its download day only; bulk volume is as traded
    assert bars["volume"].tolist() == [1000.0] * 6 + [900.0, 1800.0]
    assert not math.isnan(bars["closeadj_vendor"].iloc[5]) and bars["closeadj_vendor"].iloc[-2:].isna().all()
    assert splits["date"].tolist() == [date(2024, 1, 5), date(2024, 1, 11)]
    assert dividends[["date", "amount"]].values.tolist() == [[date(2024, 1, 3), 1.0], [date(2024, 1, 11), 0.3]]
    unchanged = security_frames(payload, None)
    assert len(unchanged[0]) == 6 and len(unchanged[1]) == 1 and len(unchanged[2]) == 1


def test_build_merges_bulk_days(tmp_path: Path):
    _us_root(tmp_path)
    fetch_bulk(make_client(FakeWide()), tmp_path, "US", date(2024, 1, 10), date(2024, 1, 11))
    info = build_store(tmp_path)
    assert info["price_rows"] == 13 and info["bulk_days"] == {"US": ["2024-01-10", "2024-01-11", 2]}
    store = EodhdStore(tmp_path)
    abc = store.resolve("ABC")
    assert abc is not None and abc.last_price_date == date(2024, 1, 11) and store.as_of == date(2024, 1, 11)


def test_sentiment_targets_skip_reused_codes_and_old_securities(tmp_path: Path):
    universe = _us_root(tmp_path)
    assert sentiment_targets(universe)["eodhd_code"].tolist() == ["GONE", "ABC"]
    build_store(tmp_path)
    securities = pd.read_parquet(tmp_path / config.STORE_DIR / config.SECURITIES)
    assert sentiment_targets(universe, securities, date(2024, 1, 1))["eodhd_code"].tolist() == ["ABC"]
    assert sentiment_targets(universe, securities, date(2025, 1, 1)).empty


def test_download_and_build_sentiment(tmp_path: Path):
    universe = _us_root(tmp_path)
    targets = sentiment_targets(universe)
    fake = FakeWide()
    client = make_client(fake)
    summary = download_sentiment(client, tmp_path, targets, batch_size=10)
    assert (summary.done, summary.failed, summary.calls) == (2, 0, 10) and fake.requests == ["/api/sentiments"]
    ids = dict(zip(universe["eodhd_code"], universe["security_id"]))
    with gzip.open(sentiment_path(tmp_path, ids["ABC"]), "rt", encoding="utf-8") as handle:
        assert len(json.load(handle)["rows"]) == 2
    assert {code: r["days"] for code, r in load_progress(tmp_path, config.SENTIMENT_PROGRESS_FILE).items()} == {"GONE": 0, "ABC": 2}
    again = download_sentiment(make_client(FakeWide()), tmp_path, targets)
    assert again.planned == 0 and again.skipped_done == 2 and again.calls == 0
    info = build_sentiment(tmp_path)
    assert info == {"files": 2, "securities_with_news": 1, "rows": 2, "first": "2024-01-02", "last": "2024-01-03"}
    table = load_sentiment(tmp_path)
    assert table.columns.tolist() == ["security_id", "date", "count", "normalized"] and table["count"].tolist() == [1, 2]
    with pytest.raises(FileNotFoundError):
        load_sentiment(tmp_path / "none")


def test_sentiment_budget_quota_and_errors(tmp_path: Path):
    universe = _us_root(tmp_path)
    targets = sentiment_targets(universe)
    capped = download_sentiment(make_client(FakeWide()), tmp_path, targets, max_calls=7, batch_size=1)
    assert capped.done == 1 and capped.calls == 5 and capped.stop_reason == "budget"
    quota = download_sentiment(make_client(FakeWide(quota_after=0)), tmp_path, targets, batch_size=1)
    assert quota.stop_reason == "quota" and quota.done == 0

    class Broken(FakeWide):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom") if request.url.path.endswith("/sentiments") else super().__call__(request)

    failed = download_sentiment(make_client(Broken()), tmp_path, targets, batch_size=1)
    assert failed.failed == 1 and load_progress(tmp_path, config.SENTIMENT_PROGRESS_FILE)["ABC"]["status"] == "error"
    assert build_sentiment(tmp_path / "empty")["rows"] == 0


def test_cli_bulk_and_sentiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cli, "_client", lambda: make_client(FakeWide()))
    base = ["--data-root", str(tmp_path)]
    assert cli.main(base + ["universe"]) == 0 and cli.main(base + ["download"]) == 0
    assert cli.main(base + ["bulk", "--start", "2024-01-10", "--end", "2024-01-11"]) == 0
    assert cli.main(base + ["bulk", "--start", "2024-01-12", "--end", "2024-01-12", "--max-calls", "100"]) == cli.EXIT_STOPPED_EARLY
    assert cli.main(base + ["build", "--no-fmp"]) == 0
    assert cli.main(base + ["sentiment", "--since", "2024-01-01", "--max-calls", "1"]) == cli.EXIT_STOPPED_EARLY
    assert cli.main(base + ["sentiment", "--since", "2024-01-01", "--codes", "ABC"]) == 0
    assert cli.main(base + ["status"]) == 0
    ids = dict(zip(load_universe(tmp_path)["eodhd_code"], load_universe(tmp_path)["security_id"].astype(int)))
    assert read_history(tmp_path, ids["ABC"]) is not None
    assert len(load_sentiment(tmp_path)) == 2
    sw = tmp_path / "sw"
    assert cli.main(["--data-root", str(sw), "universe", "--exchange", "SW"]) == 0
    assert set(load_universe(sw)["api_exchange"]) == {"SW"} and len(load_universe(sw)) == 4  # every SW venue kept (the US run drops OTCZ)

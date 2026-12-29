"""Data center rankings built from the Epoch AI files, and staleness rules."""

from datetime import date

import pytest

import country_indicators as ci


def _site(name, country="United States"):
    return {"Name": name, "Country": country, "Owner": "Acme #confident, Foo #likely"}


def _step(name, day, mw):
    return {"Data center": name, "Date": day, "Power (MW)": mw}


def test_pipeline_separates_running_from_projected(monkeypatch):
    files = {
        "data_centers": [_site("Growing"), _site("Done", "Atlantis"), _site("No timeline")],
        "data_center_timelines": [
            _step("Growing", "2999-06-01", "900"), _step("Growing", "2025-01-01", "100"),
            _step("Done", "2025-01-01", "50"),
        ],
    }
    monkeypatch.setattr(ci, "_epoch_csv", files.__getitem__)
    growing, done = ci.build_datacenter_pipeline()["rows"]
    assert (growing["name"], growing["value"]) == ("🇺🇸 Growing", 900)
    assert growing["detail"] == "Owner: Acme, Foo. 100 MW running today, full size expected 2999-06"
    assert (done["name"], done["value"]) == ("Done", 50)  # unknown country: no flag
    assert "no further expansion" in done["detail"]


def test_empty_source_is_an_error(monkeypatch):
    monkeypatch.setattr(ci, "_epoch_csv", lambda name: [])
    with pytest.raises(RuntimeError):
        ci.build_datacenter_cost()


def test_stale_reason():
    today = date(2026, 12, 29)
    assert ci.stale_reason({"as_of": "2026-12-01", "next_review": "2027-01-27"}, today) == ""
    assert "review due" in ci.stale_reason({"as_of": "2026-12-29", "next_review": "2026-12-01"}, today)
    assert "not refreshed" in ci.stale_reason({"as_of": "2026-10-01"}, today)
    assert "failed" in ci.stale_reason({"error": "boom"}, today)


def test_listed_revenue_falls_back_to_yahoo(monkeypatch):
    import cake_market

    def no_ttm(slug, metric):
        raise RuntimeError("no revenue")

    monkeypatch.setattr(ci, "_cmc_usd_bn", no_ttm)
    monkeypatch.setattr(cake_market, "yf_revenue_usd_bn", lambda ticker: 32.0)
    assert ci.listed_revenue_usd_bn("spacex", "SPCX") == (32.0, "https://finance.yahoo.com/quote/SPCX/financials")
    with pytest.raises(RuntimeError):
        ci.listed_revenue_usd_bn("spacex", None)

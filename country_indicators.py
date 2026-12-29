"""
AI investment indicators ("Who really invests in AI?").

Builds five rankings:
  - company_valuations   : most valuable AI model makers in USD (market caps from
                           companiesmarketcap.com, private rounds hand-entered)
  - company_revenues     : last-12-month revenue of the same companies (same sources)
  - datacenter_cost      : capital cost of the largest AI data centers (Epoch AI)
  - datacenter_compute   : their computing capacity, in H100 equivalents (Epoch AI)
  - datacenter_pipeline  : their planned power once complete (Epoch AI)

Usage: python country_indicators.py   # refresh data/country_indicators.json
"""

import csv
import io
import json
import logging
import re
import sys
import time
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import requests

ROOT = Path(__file__).parent
MANUAL_PATH = ROOT / "data" / "country_indicators_manual.json"
OUTPUT_PATH = ROOT / "data" / "country_indicators.json"

USER_AGENT = "Mozilla/5.0 (compatible; Veille-IA country indicators)"

# Auto-refreshed sources are considered stale past this age (refresh job broken).
AUTO_MAX_AGE_DAYS = 45

EPOCH_URL = "https://epoch.ai/data/ai-data-centers"
EPOCH_CSV_URL = "https://epoch.ai/data/data_centers/{}.csv"
COUNTRY_ISO2 = {
    "United States": "US", "China": "CN", "Malaysia": "MY", "Norway": "NO",
    "United Arab Emirates": "AE", "United Kingdom": "GB", "Indonesia": "ID",
    "Finland": "FI", "Australia": "AU", "France": "FR", "Portugal": "PT",
    "Iceland": "IS", "Sweden": "SE", "Germany": "DE", "Spain": "ES", "Italy": "IT",
    "Netherlands": "NL", "Denmark": "DK", "Ireland": "IE", "Canada": "CA",
    "Brazil": "BR", "India": "IN", "Japan": "JP", "South Korea": "KR",
    "Singapore": "SG", "Taiwan": "TW", "Thailand": "TH", "Saudi Arabia": "SA",
    "Qatar": "QA", "Israel": "IL", "South Africa": "ZA",
}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _get(url: str, params: dict | None = None, retries: int = 5) -> requests.Response:
    """GET with retry on rate limits and transient errors."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=60, headers={"User-Agent": USER_AGENT})
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp
        except (requests.RequestException, ValueError) as e:
            if attempt == retries - 1:
                raise
            wait = 3 * (attempt + 1)
            logging.warning(f"{url} failed ({e}), retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _flag(iso2: str) -> str:
    """ISO-2 code → emoji flag."""
    if len(iso2) != 2 or not iso2.isalpha():
        return ""
    return "".join(chr(0x1F1E6 + ord(c) - ord("A")) for c in iso2.upper())


# ---------------------------------------------------------------------------
# 1. Most valuable AI model makers (market caps auto, private rounds hand-entered)
# ---------------------------------------------------------------------------

_CMC_RE = {
    "marketcap": re.compile(r"Market cap: <span[^>]*>\$([\d.,]+) (Trillion|Billion|Million)"),
    "revenue": re.compile(r"current revenue \(TTM\) is <strong>\$([\d.,]+) (Trillion|Billion|Million)"),
}
_CMC_SCALE = {"Trillion": 1e3, "Billion": 1.0, "Million": 1e-3}


def _cmc_usd_bn(slug: str, metric: str) -> float:
    """Market cap or trailing-twelve-month revenue from companiesmarketcap.com."""
    page = _get(f"https://companiesmarketcap.com/{slug}/{metric}/").text
    time.sleep(1)
    m = _CMC_RE[metric].search(page)
    if not m:
        raise RuntimeError(f"companiesmarketcap layout changed: no {metric} for {slug}")
    return float(m.group(1).replace(",", "")) * _CMC_SCALE[m.group(2)]


def listed_revenue_usd_bn(slug: str | None, ticker: str | None) -> tuple[float | None, str]:
    """(trailing-12-month revenue, source URL) of a listed company. Yahoo Finance
    takes over when companiesmarketcap.com only gives the last fiscal year."""
    if slug:
        try:
            return _cmc_usd_bn(slug, "revenue"), f"https://companiesmarketcap.com/{slug}/revenue/"
        except Exception as e:
            if not ticker:
                raise
            logging.warning(f"{e}, using Yahoo Finance")
    import cake_market
    return cake_market.yf_revenue_usd_bn(ticker), f"https://finance.yahoo.com/quote/{ticker}/financials"


def _company_label(c: dict) -> str:
    return f"{_flag(c['iso2'])} {c['name']}"


def build_company_valuations(manual: dict) -> dict:
    m = manual["company_valuations"]
    today = date.today().isoformat()
    rows = []
    for c in m["companies"]:
        if c.get("market_cap_slug"):
            value = _cmc_usd_bn(c["market_cap_slug"], "marketcap")
            detail = f"Market capitalisation on {today}"
            url = f"https://companiesmarketcap.com/{c['market_cap_slug']}/marketcap/"
        else:
            value = c["valuation_usd_bn"]
            detail = f"Private: {c['round']}"
            url = c["source_url"]
        rows.append({
            "name": _company_label(c),
            "value": value,
            "detail": detail + (f". {c['note']}" if c.get("note") else ""),
            "confidence": c.get("confidence", "high"),
            "source_url": url,
        })
    return {
        "title": "Most valuable AI model makers",
        "unit": "USD bn",
        "source": m["source"],
        "source_url": "https://companiesmarketcap.com/",
        "as_of": today,
        "next_review": m["next_review"],
        "note": m.get("note", ""),
        "rows": rows,
    }


def build_company_revenues(manual: dict) -> dict:
    """Last-twelve-month revenue of the same companies. Companies without a
    revenue figure (small private labs) are left out."""
    m = manual["company_valuations"]
    today = date.today().isoformat()
    rows = []
    for c in m["companies"]:
        if c.get("market_cap_slug"):
            value, url = listed_revenue_usd_bn(c["market_cap_slug"], c.get("ticker"))
            if value is None:
                raise RuntimeError(f"no trailing revenue for {c['name']}")
            detail = "Revenue over the last 12 reported months"
            confidence = "high"
        elif c.get("revenue"):
            r = c["revenue"]
            value, detail, url = r["usd_bn"], r["period"], r["source_url"]
            confidence = r.get("confidence", "high")
        else:
            continue
        rows.append({
            "name": _company_label(c),
            "value": value,
            "detail": detail + (f". {c['revenue']['note']}" if c.get("revenue", {}).get("note") else ""),
            "confidence": confidence,
            "source_url": url,
        })
    return {
        "title": "Revenue of the most valuable AI model makers",
        "unit": "USD bn",
        "source": "companiesmarketcap.com and Yahoo Finance (listed), filings and press reports (private)",
        "source_url": "https://companiesmarketcap.com/",
        "as_of": today,
        "next_review": m["next_review"],
        "note": "Last 12 months, whole company. Hatched = press-reported, not audited.",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Largest AI data centers (Epoch AI, CC BY 4.0)
# ---------------------------------------------------------------------------

@lru_cache
def _epoch_csv(name: str) -> list[dict]:
    text = _get(EPOCH_CSV_URL.format(name)).content.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _site_owner(site: dict) -> str:
    """Owner without Epoch's confidence tags ("SpaceXAI #confident")."""
    return re.sub(r"\s*#\w+", "", site["Owner"]) or "unknown"


def _site_label(site: dict) -> str:
    return f"{_flag(COUNTRY_ISO2.get(site['Country'], ''))} {site['Name']}".strip()


def _datacenter_indicator(title: str, unit: str, note: str, rows: list[dict]) -> dict:
    if not rows:
        raise RuntimeError("Epoch AI data centers: no usable row")
    return {
        "title": title,
        "unit": unit,
        "source": "Epoch AI, AI data centers (CC BY 4.0)",
        "source_url": EPOCH_URL,
        "as_of": date.today().isoformat(),
        "note": note,
        "rows": rows,
    }


def build_datacenter_cost() -> dict:
    return _datacenter_indicator(
        "Most expensive AI data centers", "USD bn",
        "Estimated cost of what is already running, in 2025 dollars.",
        [{
            "name": _site_label(s),
            "value": float(s["Current total capital cost (2025 USD billions)"]),
            "detail": f"Owner: {_site_owner(s)}. Chips, buildings and equipment",
        } for s in _epoch_csv("data_centers") if float(s["Current total capital cost (2025 USD billions)"] or 0) > 0],
    )


def build_datacenter_compute() -> dict:
    return _datacenter_indicator(
        "Most powerful AI data centers", "H100 equivalents",
        "Estimated computing capacity already running.",
        [{
            "name": _site_label(s),
            "value": float(s["Current H100 equivalents"]),
            "detail": f"Owner: {_site_owner(s)}. Chips: {s['Current chip types'] or 'unknown'}",
        } for s in _epoch_csv("data_centers") if float(s["Current H100 equivalents"] or 0) > 0],
    )


def build_datacenter_pipeline() -> dict:
    """Power of each site at the end of its timeline, whose future dates are projections."""
    today = date.today().isoformat()
    timelines: dict[str, list[dict]] = {}
    for r in sorted(_epoch_csv("data_center_timelines"), key=lambda r: r["Date"]):
        timelines.setdefault(r["Data center"], []).append(r)
    rows = []
    for s in _epoch_csv("data_centers"):
        steps = timelines.get(s["Name"])
        if not steps:
            continue
        last = steps[-1]
        now = next((float(r["Power (MW)"] or 0) for r in reversed(steps) if r["Date"] <= today), 0.0)
        rows.append({
            "name": _site_label(s),
            "value": float(last["Power (MW)"] or 0),
            "detail": f"Owner: {_site_owner(s)}. {now:,.0f} MW running today, "
                      + (f"full size expected {last['Date'][:7]}" if last["Date"] > today else "no further expansion tracked"),
        })
    return _datacenter_indicator(
        "Largest AI data centers once complete", "MW",
        "Running and planned power; future capacity is a projection.", rows,
    )


# ---------------------------------------------------------------------------
# Staleness — used by the dashboard badge and the Telegram reminder
# ---------------------------------------------------------------------------

def load_indicators() -> dict:
    """Read the generated file; {} if it does not exist yet."""
    try:
        return json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stale_reason(ind: dict, today: date | None = None) -> str:
    """Why an indicator needs attention, or '' if it is up to date."""
    today = today or date.today()
    if ind.get("error"):
        return f"last refresh failed: {ind['error']}"
    if ind.get("next_review") and today > date.fromisoformat(ind["next_review"]):
        return f"review due since {ind['next_review']}"
    if ind.get("as_of"):
        age = (today - date.fromisoformat(ind["as_of"])).days
        if age > AUTO_MAX_AGE_DAYS:
            return f"not refreshed for {age} days"
    return ""


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------

def refresh() -> dict:
    manual = json.loads(MANUAL_PATH.read_text(encoding="utf-8"))
    previous = load_indicators()

    builders = {
        "company_valuations": lambda: build_company_valuations(manual),
        "company_revenues": lambda: build_company_revenues(manual),
        "datacenter_cost": build_datacenter_cost,
        "datacenter_compute": build_datacenter_compute,
        "datacenter_pipeline": build_datacenter_pipeline,
    }
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for key, build in builders.items():
        try:
            ind = build()
            ind["rows"].sort(key=lambda r: -r["value"])
            out[key] = ind
            logging.info(f"{key}: {len(ind['rows'])} rows")
        except Exception as e:  # keep the last good data if one source breaks
            logging.error(f"{key}: refresh failed: {e}")
            out[key] = {**previous.get(key, {}), "error": str(e)[:200]}

    OUTPUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    result = refresh()
    failed = [k for k, v in result.items() if isinstance(v, dict) and v.get("error")]
    sys.exit(1 if failed else 0)

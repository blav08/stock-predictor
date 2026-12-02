"""Build the compact data snapshot the Streamlit app reads (app_data/, committed to git).

The full pipeline keeps ~0.5 GB of raw SEC / price data in data/ (not in git). A hosted
app cannot run that pipeline on every visit, so this script exports only the small,
already-computed tables the app needs.

Run after notebooks 01-05:   python scripts/build_app_snapshot.py
Only some parts:              python scripts/build_app_snapshot.py companies backtest
Parts: companies, text, backtest (default: all)
"""
from __future__ import annotations

import json
import sys
from datetime import date

import pandas as pd
import yfinance as yf

from stockpred.backtest import quintile_backtest
from stockpred.config import PROJECT_ROOT, load_settings
from stockpred.factors import FACTOR_DIRECTION, composite_score
from stockpred.text import load_section, new_sentences

OUT = PROJECT_ROOT / "app_data"
NEW_SENTENCE_YEARS = 6          # keep the app light: last N fiscal years per company
MAX_SENTENCES = 60              # per company, year and section

settings = load_settings()
P = settings.processed_dir
OUT.mkdir(exist_ok=True)


def save(df: pd.DataFrame, name: str) -> None:
    path = OUT / f"{name}.parquet"
    df.to_parquet(path, index=False, compression="zstd")
    print(f"{name:<22} {len(df):>7,} rows  {path.stat().st_size / 1e6:6.2f} MB")


PARTS = set(sys.argv[1:]) or {"companies", "text", "backtest"}
wiki = pd.read_csv(settings.raw_dir / "sp500_constituents.csv")
wiki["ticker"] = wiki["ticker"].str.replace(".", "-", regex=False)
meta_path = OUT / "meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
meta["snapshot_date"] = date.today().isoformat()


def build_companies() -> None:
    # ---- companies: current S&P 500 members with fundamentals --------------------------
    full = pd.read_parquet(P / "fundamentals_full.parquet")
    full = full[[c for c in full.columns if not c.startswith("f_")]]          # drop F-score internals
    fundamentals = full[full["ticker"].isin(wiki["ticker"])]
    companies = wiki[wiki["ticker"].isin(fundamentals["ticker"])][["ticker", "name", "sector", "sub_industry"]].copy()
    # latest close in one batch request (the monthly price cache is never refreshed automatically)
    raw = yf.download(companies["ticker"].tolist(), period="5d", auto_adjust=False, progress=False)["Close"].ffill()
    price_date = raw.index.max()
    companies["price"] = companies["ticker"].map(raw.iloc[-1])
    top50 = pd.read_csv(P / "universe.csv")
    companies["top50"] = companies["ticker"].isin(top50["ticker"].str.replace(".", "-", regex=False))
    # market cap: Yahoo-based value from notebook 01 for the top 50 (handles multi-class shares),
    # otherwise month-end price x latest diluted shares
    computed = companies["price"] * companies["ticker"].map(
        fundamentals.sort_values("fiscal_year").groupby("ticker")["diluted_shares"].last())
    yahoo = dict(zip(top50["ticker"].str.replace(".", "-", regex=False), top50["market_cap"]))
    companies["market_cap"] = companies["ticker"].map(yahoo).fillna(computed)
    save(companies, "companies")
    save(fundamentals, "fundamentals")

    meta.update(price_date=price_date.date().isoformat(), n_companies=int(companies["ticker"].nunique()))


def build_text() -> None:
    # ---- 10-K text (top 50) ------------------------------------------------------------
    text = pd.read_parquet(P / "text_features.parquet")
    filings = pd.read_parquet(P / "text_filings.parquet")
    text["ticker"] = text["ticker"].str.replace(".", "-", regex=False)
    filings["ticker"] = filings["ticker"].str.replace(".", "-", regex=False)
    save(text, "text_features")

    sections_dir = settings.data_dir / "interim" / "sections"
    rows = []
    for ticker, f in filings.groupby("ticker"):
        f = f.sort_values("fiscal_year").reset_index(drop=True)
        for i in range(max(1, len(f) - NEW_SENTENCE_YEARS), len(f)):
            cur, prev = f.iloc[i], f.iloc[i - 1]
            for section in ("risk_factors", "mdna"):
                a = load_section(sections_dir, cur["cik"], cur["accession"], section)
                b = load_section(sections_dir, prev["cik"], prev["accession"], section)
                if not a or not b:
                    continue
                added = new_sentences(a, b)
                rows += [{"ticker": ticker, "fiscal_year": int(cur["fiscal_year"]), "section": section,
                          "rank": k, "n_new": len(added), "sentence": s}
                         for k, s in enumerate(added[:MAX_SENTENCES])]
    save(pd.DataFrame(rows), "new_sentences")



def build_backtest() -> None:
    # ---- backtest results --------------------------------------------------------------
    table = pd.read_parquet(P / "factor_table.parquet")
    if "sector" not in table:
        table["sector"] = table["ticker"].map(dict(zip(wiki["ticker"], wiki["sector"]))).fillna("Unknown")
    FACTORS = ["fscore", "gross_prof", "earnings_yield", "fcf_yield", "revenue_growth", "mom_12_1", "dcf_mos"]
    COMPOSITE = ["fscore", "gross_prof", "earnings_yield", "fcf_yield", "mom_12_1", "dcf_mos"]
    for f in FACTORS:
        table[f"{f}_signed"] = table[f] * FACTOR_DIRECTION[f]
    table["composite_raw"] = composite_score(table, COMPOSITE)
    table["composite"] = composite_score(table, COMPOSITE, group_col="sector")

    runs = {f: quintile_backtest(table, f"{f}_signed", f) for f in FACTORS}
    runs["composite_raw"] = quintile_backtest(table, "composite_raw", "composite_raw")
    runs["composite"] = quintile_backtest(table, "composite", "composite")

    summary = pd.DataFrame([{**r.summary(), "factor": k} for k, r in runs.items()])
    series = []
    for k, r in runs.items():
        df = r.quintiles.copy()
        df["benchmark"], df["long_short"], df["ic"] = r.benchmark, r.long_short, r.ic
        series.append(df.reset_index().assign(factor=k))
    save(summary, "backtest_summary")
    save(pd.concat(series, ignore_index=True), "backtest_series")

    # ---- today's ranking ---------------------------------------------------------------
    latest = table[table["month_end"] == table["month_end"].max()].dropna(subset=["composite"])
    ranking = latest[["ticker", "sector", "composite", "composite_raw", *FACTORS]].sort_values("composite", ascending=False)
    save(ranking, "ranking")

    meta.update(
        ranking_date=latest["month_end"].max().date().isoformat(),
        backtest_start=table["month_end"].min().date().isoformat(),
        backtest_end=max(r.quintiles.index.max() for r in runs.values() if len(r.quintiles)).date().isoformat(),
    )


if __name__ == "__main__":
    for part, fn in [("companies", build_companies), ("text", build_text), ("backtest", build_backtest)]:
        if part in PARTS:
            fn()
    meta_path.write_text(json.dumps(meta, indent=2))
    print(meta)

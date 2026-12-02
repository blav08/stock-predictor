"""Data access for the Streamlit app: reads the committed snapshot in app_data/.

@st.cache_data keeps each table in memory after the first load, so switching pages
or moving a slider does not re-read the parquet files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app_data"
# make `import stockpred` work on Streamlit Cloud without installing the package
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

GITHUB_URL = "https://github.com/blav08/stock-predictor"


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data(show_spinner=False)
def meta() -> dict:
    return json.loads((DATA / "meta.json").read_text())


def company_options(top50_only: bool = False) -> list[str]:
    c = table("companies")
    if top50_only:
        c = c[c["top50"]]
    c = c.sort_values("market_cap", ascending=False)
    return c["ticker"].tolist()


def label(ticker: str) -> str:
    c = table("companies").set_index("ticker")
    return f"{ticker} – {c.loc[ticker, 'name']}" if ticker in c.index else ticker


def footer() -> None:
    m = meta()
    st.caption(f"Data snapshot {m['snapshot_date']} · prices as of {m['price_date']} · "
               f"sources: SEC EDGAR, Wikipedia, fja05680/sp500, Yahoo Finance · "
               f"[source code]({GITHUB_URL}) · educational project, not investment advice")

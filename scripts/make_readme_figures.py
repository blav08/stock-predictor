"""Render the static PNG figures used in README.md (GitHub cannot display Plotly charts).

Run after notebooks 01-05:   python scripts/make_readme_figures.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")                     # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stockpred.backtest import cumulative, quintile_backtest
from stockpred.config import PROJECT_ROOT, load_settings
from stockpred.factors import FACTOR_DIRECTION, composite_score
from stockpred.valuation_mc import estimate_inputs, simulate

OUT = PROJECT_ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
Q_COLORS = ["#c0392b", "#e67e22", "#95a5a6", "#5dade2", "#1e8449"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

settings = load_settings()
P = settings.processed_dir


def fundamentals_figure(ticker: str = "NVDA") -> None:
    panel = pd.read_parquet(P / "fundamentals_annual.parquet")
    df = panel[panel["ticker"] == ticker].sort_values("fiscal_year")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].bar(df["fiscal_year"], df["revenue"] / 1e9, color="#2c7fb8", label="Revenue")
    axes[0].bar(df["fiscal_year"], df["free_cash_flow"] / 1e9, color="#1e8449", width=0.5, label="Free cash flow")
    axes[0].set_title("Revenue & FCF (USD bn)"); axes[0].legend(frameon=False)
    for col, label in [("gross_margin", "Gross"), ("operating_margin", "Operating"), ("net_margin", "Net")]:
        axes[1].plot(df["fiscal_year"], df[col] * 100, marker="o", ms=3, label=label)
    axes[1].set_title("Margins (%)"); axes[1].legend(frameon=False)
    axes[2].bar(df["fiscal_year"], df["eps_diluted"], color="#6c3483")
    axes[2].set_title("EPS diluted, split-adjusted (USD)")
    fig.suptitle(f"{ticker} – annual fundamentals from SEC XBRL (10-K, as first reported)", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "fundamentals.png"); plt.close(fig)


def text_figure(path=None) -> None:
    path = path or P / "text_features.parquet"
    if not path.exists():
        print("text_features.parquet missing - run notebook 02 first; skipping text figure")
        return
    text = pd.read_parquet(path)
    df = text[(text["section"] == "risk_factors") & text["extracted"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for t, color in [("AAPL", "#555"), ("NVDA", "#1e8449"), ("XOM", "#c0392b")]:
        g = df[df["ticker"] == t].sort_values("fiscal_year")
        axes[0].plot(g["fiscal_year"], g["share_new_sentences"] * 100, marker="o", ms=3, label=t, color=color)
        axes[1].plot(g["fiscal_year"], g["lm_uncertainty"] * 100, marker="o", ms=3, label=t, color=color)
    axes[0].set_title("Risk Factors: new sentences vs. last year (%)")
    axes[1].set_title("Risk Factors: Loughran-McDonald uncertainty words (%)")
    for ax in axes:
        ax.legend(frameon=False)
    fig.suptitle("10-K text signals", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "text_signals.png"); plt.close(fig)


def valuation_figure(ticker: str = "MSFT") -> None:
    panel = pd.read_parquet(P / "fundamentals_annual.parquet")
    uni = pd.read_csv(P / "universe.csv").set_index("ticker")
    inputs, a = estimate_inputs(panel, ticker, uni.loc[ticker, "price"], uni.loc[ticker, "sub_industry"])
    res = simulate(inputs, a)
    v = res.values
    lo, hi = np.percentile(v, [1, 99])
    p = res.percentiles()
    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.hist(v[(v >= lo) & (v <= hi)], bins=80, color="#2c7fb8", alpha=0.8)
    ax.axvline(res.price, color="#c0392b", lw=2.5, label=f"price {res.price:,.0f}")
    for q, ls in [(5, ":"), (50, "--"), (95, ":")]:
        ax.axvline(p[q], color="#333", ls=ls, lw=1, label=f"P{q} {p[q]:,.0f}")
    ax.set_xlabel("intrinsic value per share (USD)"); ax.set_ylabel("paths"); ax.legend(frameon=False)
    ax.set_title(f"{ticker} – Monte Carlo DCF, {len(v):,} paths · P(value > price) = {res.prob_undervalued:.0%} · "
                 f"growth {a.growth_mean:.0%}±{a.growth_sd:.0%}, FCF margin {a.margin_mean:.0%}, WACC {a.wacc_mean:.0%}",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "mc_dcf.png"); plt.close(fig)


def backtest_figures() -> None:
    table = pd.read_parquet(P / "factor_table.parquet")
    factors = ["fscore", "gross_prof", "earnings_yield", "fcf_yield", "revenue_growth", "mom_12_1", "dcf_mos"]
    names = {"fscore": "F-score", "gross_prof": "Gross prof.", "earnings_yield": "Earnings yield",
             "fcf_yield": "FCF yield", "revenue_growth": "Rev. growth", "mom_12_1": "Momentum 12-1",
             "dcf_mos": "MC DCF MoS"}
    summaries = {}
    for f in factors:
        table[f"{f}_s"] = table[f] * FACTOR_DIRECTION[f]
        summaries[names[f]] = quintile_backtest(table, f"{f}_s", f).summary()
    comp = ["fscore", "gross_prof", "earnings_yield", "fcf_yield", "mom_12_1", "dcf_mos"]
    table["c_raw"] = composite_score(table, comp)
    table["c_neutral"] = composite_score(table, comp, group_col="sector")
    raw, neutral = quintile_backtest(table, "c_raw"), quintile_backtest(table, "c_neutral")
    summaries["Composite"] = raw.summary()
    summaries["Composite\n(sector-neutral)"] = neutral.summary()

    s = pd.DataFrame(summaries).T
    fig, ax = plt.subplots(figsize=(13, 4.4))
    x = np.arange(len(s))
    for i in range(5):
        ax.bar(x + (i - 2) * 0.16, s[f"Q{i + 1}_ann"].astype(float) * 100, 0.16, color=Q_COLORS[i], label=f"Q{i + 1}")
    ax.set_xticks(x, s.index); ax.set_ylabel("% p.a.")
    ax.set_ylim(s[[f"Q{i}_ann" for i in range(1, 6)]].astype(float).min().min() * 100 - 2, None)
    for xi, t in zip(x, s["LS_tstat"].astype(float)):
        ax.text(xi, ax.get_ylim()[1] * 0.98, f"t={t:.1f}", ha="center", va="top", fontsize=9)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title("Annualised return by quintile (Q1 = worst score → Q5 = best), point-in-time S&P 500, "
                 f"{raw.quintiles.index.min():%b %Y} – {raw.quintiles.index.max():%b %Y}",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "backtest_quintiles.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(cumulative(raw.long_short), color="#6c3483", label="Composite long-short Q5 − Q1")
    ax.plot(cumulative(neutral.long_short), color="#e67e22", label="Composite long-short, sector-neutral")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_ylabel("growth of 1 USD"); ax.legend(frameon=False)
    ax.set_title("The raw composite's edge is a sector tilt – it disappears once ranks are taken within sectors",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "backtest_longshort.png"); plt.close(fig)


if __name__ == "__main__":
    fundamentals_figure()
    text_figure()
    valuation_figure()
    backtest_figures()
    print(f"Figures written to {OUT}")

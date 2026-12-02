import streamlit as st

from data import GITHUB_URL, footer, meta, table

m = meta()
st.title("📈 Stock Predictor")
st.markdown(
    "**Can the annual reports of S&P 500 companies help pick stocks?** "
    "This app shows the results of an end-to-end pipeline built only from free data: "
    "SEC filings → fundamentals and 10-K text signals → Monte Carlo DCF valuation → "
    "point-in-time factor backtest."
)

s = table("backtest_summary").set_index("factor")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies", f"{m['n_companies']}")
c2.metric("Backtest period", f"{m['backtest_start'][:7]} → {m['backtest_end'][:7]}")
c3.metric("Best single factor t-stat", f"{s.drop(index=['composite', 'composite_raw'])['LS_tstat'].max():.1f}",
          help="Long-short t-statistic; > 2 would be considered significant")
c4.metric("Sector-neutral composite, long-short p.a.", f"{s.loc['composite', 'LS_ann']:+.1%}")

st.subheader("Key findings")
st.markdown(f"""
1. **No single factor is statistically significant** in US large caps over {m['backtest_start'][:4]}–{m['backtest_end'][:4]}
   (all |t| < 2). FCF yield and the Monte Carlo DCF margin of safety point the right way but are not robust.
2. The **raw composite's** modest edge is a **sector tilt** – it disappears once companies are ranked within
   their own sector, and after ~10 bps trading costs.
3. Conclusion: a **research and screening tool**, not a trading strategy.
""")

st.subheader("What you can do here")
st.markdown("""
| Page | What it shows |
|---|---|
| 📊 **Company fundamentals** | 15 years of annual data from SEC XBRL (as first reported), margins, FCF, split-adjusted EPS, peer comparison |
| 📝 **10-K text signals** | Loughran–McDonald sentiment and year-over-year change of *Risk Factors* / *MD&A*, including the **newly added sentences** |
| 🎲 **Monte Carlo DCF** | 10,000 simulated futures → distribution of intrinsic value; change every assumption with sliders |
| 🧪 **Factor backtest** | Monthly quintile portfolios of point-in-time S&P 500 members, robustness, IC |
| 🏆 **Today's ranking** | Latest composite ranking – a starting point for research, not a buy list |
""")

st.info("Data is a periodic snapshot, not live. Prices are month-end closes. "
        "Survivorship gap: acquired / bankrupt companies are missing from the backtest (~72 % coverage in 2011, "
        "~97 % in 2025).", icon="ℹ️")
st.markdown(f"Methodology, code and tests: [{GITHUB_URL}]({GITHUB_URL})")
footer()

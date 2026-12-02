import streamlit as st

from data import footer, meta, table

m = meta()
st.title("🏆 Today's ranking")
st.markdown(f"""
Composite score as of **{m['ranking_date']}** = average percentile rank of F-score, gross profitability, earnings yield,
FCF yield, 12-1 momentum and the Monte Carlo DCF margin of safety.
**Sector-neutral** ranks companies only against their own sector.

⚠️ The backtest shows **no robust edge** for this score – use it to find companies worth a closer look
(fundamentals, 10-K text, interactive DCF), not as a buy list.
""")

r = table("ranking")
c1, c2 = st.columns([1, 2])
version = c1.radio("Score", ["composite", "composite_raw"], horizontal=True,
                   format_func={"composite": "Sector-neutral", "composite_raw": "Raw"}.get)
sectors = c2.multiselect("Sectors", sorted(r["sector"].unique()), placeholder="All sectors")
if sectors:
    r = r[r["sector"].isin(sectors)]
r = r.sort_values(version, ascending=False).reset_index(drop=True)
r.index += 1

cols = {"ticker": "Ticker", "sector": "Sector", version: "Score", "fscore": "F-score",
        "earnings_yield": "Earnings yield", "fcf_yield": "FCF yield", "dcf_mos": "DCF vs price",
        "mom_12_1": "Momentum 12-1", "gross_prof": "Gross prof.", "revenue_growth": "Rev. growth"}
view = r[list(cols)].rename(columns=cols)
st.dataframe(
    view.style.format({"Score": "{:.2f}", "F-score": "{:.1f}", "Earnings yield": "{:.1%}", "FCF yield": "{:.1%}",
                       "DCF vs price": "{:+.0%}", "Momentum 12-1": "{:+.0%}", "Gross prof.": "{:.1%}",
                       "Rev. growth": "{:+.1%}"}, na_rep="–")
    .background_gradient(subset=["Score"], cmap="RdYlGn", vmin=0, vmax=1),
    width="stretch", height=600)
st.caption("DCF vs price = Monte Carlo median value / month-end price − 1 (financials excluded). "
           "Missing values = data not tagged or not applicable.")
footer()

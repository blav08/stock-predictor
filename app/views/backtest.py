from types import SimpleNamespace

import streamlit as st

from data import footer, meta, table
from stockpred.plots import backtest_figure, ic_figure, quintile_bar_figure

NAMES = {
    "fscore": "Piotroski F-score", "gross_prof": "Gross profitability", "earnings_yield": "Earnings yield",
    "fcf_yield": "FCF yield", "revenue_growth": "Revenue growth", "mom_12_1": "Momentum 12-1",
    "dcf_mos": "Monte Carlo DCF margin of safety", "composite_raw": "Composite (raw)",
    "composite": "Composite (sector-neutral)",
}

m = meta()
st.title("🧪 Factor backtest")
st.markdown(f"""
Every month end from **{m['backtest_start'][:7]}** to **{m['backtest_end'][:7]}**: take the companies that were in the
S&P 500 **at that date**, compute each factor from data public at that date (10-K filing date, month-end price),
split them into 5 equal-weighted portfolios (Q1 worst … Q5 best) and hold for one month.
A working factor rises from Q1 to Q5 and has a long-short t-stat above ~2.
""")

summary = table("backtest_summary").set_index("factor")
series = table("backtest_series")
summary.index = summary.index.map(lambda k: NAMES.get(k, k))

st.plotly_chart(quintile_bar_figure(summary), width="stretch")

show = summary[["Q1_ann", "Q5_ann", "LS_ann", "LS_tstat", "IC_mean", "IC_tstat", "turnover_Q5", "avg_names"]].rename(
    columns={"Q1_ann": "Q1 p.a.", "Q5_ann": "Q5 p.a.", "LS_ann": "Long-short p.a.", "LS_tstat": "t-stat",
             "IC_mean": "IC", "IC_tstat": "IC t-stat", "turnover_Q5": "Q5 turnover / month", "avg_names": "Avg. names"})
st.dataframe(show.style.format({"Q1 p.a.": "{:.1%}", "Q5 p.a.": "{:.1%}", "Long-short p.a.": "{:+.1%}",
                                "t-stat": "{:.2f}", "IC": "{:.3f}", "IC t-stat": "{:.2f}",
                                "Q5 turnover / month": "{:.0%}", "Avg. names": "{:.0f}"})
             .background_gradient(subset=["t-stat", "IC t-stat"], cmap="RdYlGn", vmin=-3, vmax=3),
             width="stretch")

st.subheader("Detail")
key = st.selectbox("Factor", list(NAMES), index=list(NAMES).index("composite"), format_func=NAMES.get)
s = series[series["factor"] == key].set_index("month_end").sort_index()
result = SimpleNamespace(name=NAMES[key], quintiles=s[["Q1", "Q2", "Q3", "Q4", "Q5"]],
                         benchmark=s["benchmark"], long_short=s["long_short"], ic=s["ic"])
st.plotly_chart(backtest_figure(result), width="stretch")
st.plotly_chart(ic_figure(result), width="stretch")

st.subheader("Conclusions")
st.markdown("""
* **No factor is significant** (|t| < 2). FCF yield and the DCF margin of safety point the right way but do not hold in
  both halves of the sample.
* The **raw composite** reaches an IC t-stat around 2 – but compare it with the **sector-neutral** version: the edge
  came from overweighting cheap sectors, not from picking better companies, and it disappears after ~10 bps costs.
* **Remaining biases:** acquired / bankrupt companies have no free price data (survivorship gap), sectors are today's
  GICS classification, no transaction costs in the table above, 9 strategies tested → one t ≈ 2 can be luck.
""")
footer()

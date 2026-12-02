import streamlit as st

from data import company_options, footer, label, table
from stockpred.plots import LABELS, compare_figure, trend_figure

st.title("📊 Company fundamentals")
st.caption("Annual 10-K values from SEC XBRL, **as first reported** (later restatements ignored), "
           "EPS split-adjusted to today's share basis.")

panel = table("fundamentals")
companies = table("companies").set_index("ticker")
options = company_options()

tab_one, tab_compare = st.tabs(["Single company", "Compare companies"])

with tab_one:
    ticker = st.selectbox("Company", options, format_func=label, key="fund_ticker")
    df = panel[panel["ticker"] == ticker].sort_values("fiscal_year")
    last = df.dropna(subset=["revenue"]).iloc[-1]
    info = companies.loc[ticker]
    st.markdown(f"**{info['name']}** · {info['sector']} · {info['sub_industry']} · latest fiscal year **{int(last['fiscal_year'])}**")

    def pct(x):
        return "–" if x != x else f"{x:.1%}"

    c = st.columns(6)
    c[0].metric("Revenue", f"{last['revenue'] / 1e9:,.1f} bn", pct(last.get("revenue_growth")))
    c[1].metric("Gross margin", pct(last.get("gross_margin")))
    c[2].metric("Operating margin", pct(last.get("operating_margin")))
    c[3].metric("FCF margin", pct(last.get("fcf_margin")))
    c[4].metric("ROE", pct(last.get("roe")))
    c[5].metric("Piotroski F-score", "–" if last.get("fscore") != last.get("fscore") else f"{last['fscore']:.1f} / 9")

    available = [k for k in LABELS if k in df.columns and df[k].notna().any()]
    default = [m for m in ["revenue", "net_income", "free_cash_flow", "eps_diluted",
                           "gross_margin", "operating_margin", "roe", "revenue_growth"] if m in available]
    metrics = st.multiselect("Metrics", available, default=default, format_func=lambda k: LABELS[k])
    if metrics:
        st.plotly_chart(trend_figure(panel, ticker, metrics), width="stretch")
    with st.expander("Raw data"):
        cols = ["fiscal_year", "available_date", *[m for m in available]]
        st.dataframe(df[cols].set_index("fiscal_year"), width="stretch")

with tab_compare:
    default_peers = options[:5]
    peers = st.multiselect("Companies", options, default=default_peers, format_func=label, max_selections=12)
    metric = st.selectbox("Metric", [k for k in LABELS if k in panel.columns],
                          index=list(LABELS).index("operating_margin"), format_func=lambda k: LABELS[k])
    if peers:
        st.plotly_chart(compare_figure(panel, peers, metric), width="stretch")

st.caption("Gaps = the company did not tag that XBRL concept (e.g. banks have no gross profit).")
footer()

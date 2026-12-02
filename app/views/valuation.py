import numpy as np
import streamlit as st

from data import company_options, footer, label, table
from stockpred.plots import mc_histogram_figure, sensitivity_heatmap
from stockpred.valuation_mc import estimate_inputs, sensitivity_grid, simulate

st.title("🎲 Monte Carlo DCF")
st.caption("Two-stage DCF over 10 years (high growth for N years → linear fade → Gordon terminal value). "
           "Growth, margin, WACC and terminal growth are random; defaults come from the company's last 5 years. "
           "Change any assumption – the result is only as good as the inputs.")

panel = table("fundamentals")
companies = table("companies").set_index("ticker")

c1, c2, c3 = st.columns([2, 1, 1])
ticker = c1.selectbox("Company", company_options(), format_func=label)
basis = c2.radio("Margin basis", ["fcf", "net"], horizontal=True,
                 format_func={"fcf": "FCF margin", "net": "Net margin"}.get,
                 help="FCF margin is depressed during heavy investment (Amazon, Walmart); net margin ≈ normalised FCF")
info = companies.loc[ticker]
price = c3.number_input("Price (USD)",
                        value=float(info["price"]) if info["price"] == info["price"] else 100.0, min_value=0.01)

fallback = info["market_cap"] / info["price"] if info["price"] == info["price"] else None
try:
    inputs, defaults = estimate_inputs(panel, ticker, price, info["sub_industry"], fallback, margin_basis=basis)
except ValueError as exc:
    st.error(f"Cannot value {ticker}: {exc}")
    st.stop()

# slider widgets keep their own state; keys include ticker + basis so a new company starts from its defaults
key = f"{ticker}_{basis}"
if st.sidebar.button("↺ Reset to history", width="stretch"):
    for k in list(st.session_state):
        if k.endswith(key):
            del st.session_state[k]

st.sidebar.header("Assumptions")


def pct_slider(name, lo, hi, step, value, help=None):
    v = st.sidebar.slider(name, lo * 100, hi * 100, float(np.clip(value, lo, hi)) * 100, step * 100,
                          format="%.1f%%", key=f"{name}_{key}", help=help)
    return v / 100


a = defaults.with_(
    growth_mean=pct_slider("Revenue growth (yrs 1–N)", -0.10, 0.50, 0.005, defaults.growth_mean),
    growth_sd=pct_slider("Growth uncertainty ±", 0.0, 0.30, 0.005, defaults.growth_sd),
    margin_mean=pct_slider("Margin", -0.20, 0.70, 0.005, defaults.margin_mean),
    margin_sd=pct_slider("Margin uncertainty ±", 0.0, 0.20, 0.005, defaults.margin_sd),
    wacc_mean=pct_slider("WACC", 0.05, 0.15, 0.0025, defaults.wacc_mean, "discount rate"),
    wacc_sd=pct_slider("WACC uncertainty ±", 0.0, 0.03, 0.0025, defaults.wacc_sd),
    terminal_growth=pct_slider("Terminal growth", 0.0, 0.04, 0.0025, defaults.terminal_growth),
    high_growth_years=st.sidebar.slider("High-growth years", 1, 10, defaults.high_growth_years, key=f"years_{key}"),
)

res = simulate(inputs, a)
p = res.percentiles()
m = st.columns(5)
m[0].metric("P(value > price)", f"{res.prob_undervalued:.0%}")
m[1].metric("Median value", f"{p[50]:,.0f} USD", f"{res.margin_of_safety:+.0%} vs price")
m[2].metric("5th percentile", f"{p[5]:,.0f} USD")
m[3].metric("95th percentile", f"{p[95]:,.0f} USD")
m[4].metric("Base revenue", f"{inputs.revenue / 1e9:,.1f} bn", f"FY{inputs.fiscal_year}", delta_color="off")
for w in res.warnings:
    st.warning(w, icon="⚠️")

st.plotly_chart(mc_histogram_figure(res, ticker), width="stretch")
st.plotly_chart(sensitivity_heatmap(sensitivity_grid(inputs, a), inputs.price), width="stretch")
st.caption(f"Net cash {inputs.net_cash / 1e9:,.1f} bn (cash − long-term debt; short-term debt and leases ignored) · "
           f"diluted shares {inputs.shares / 1e9:,.2f} bn · {a.n_sims:,} paths, fixed random seed")
footer()

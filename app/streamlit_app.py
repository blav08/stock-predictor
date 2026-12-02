"""Stock Predictor – Streamlit app (entry point for Streamlit Community Cloud).

Local run:  streamlit run app/streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="Stock Predictor", page_icon="📈", layout="wide")

pages = st.navigation([
    st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/company.py", title="Company fundamentals", icon="📊"),
    st.Page("views/text.py", title="10-K text signals", icon="📝"),
    st.Page("views/valuation.py", title="Monte Carlo DCF", icon="🎲"),
    st.Page("views/backtest.py", title="Factor backtest", icon="🧪"),
    st.Page("views/ranking.py", title="Today's ranking", icon="🏆"),
])
pages.run()

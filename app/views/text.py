import streamlit as st

from data import company_options, footer, label, table
from stockpred.plots import SECTION_LABELS, text_trend_figure

st.title("📝 10-K text signals")
st.caption("Item 1A *Risk Factors* and Item 7 *MD&A* extracted from each annual report (top 50 companies). "
           "Sentiment = Loughran–McDonald finance dictionary; change = share of sentences without a ≥ 80 % "
           "word match in last year's text (idea from *Lazy Prices*, Cohen, Malloy & Nguyen 2020).")

text = table("text_features")
sentences = table("new_sentences")
ticker = st.selectbox("Company", company_options(top50_only=True), format_func=label)

st.plotly_chart(text_trend_figure(text, ticker), width="stretch")
st.caption("Risk Factors are written to sound negative – watch the **change** over time, not the level.")

st.subheader("What is new this year?")
s = sentences[sentences["ticker"] == ticker]
if s.empty:
    st.info("No sentence-level data for this company in the snapshot.")
else:
    c1, c2 = st.columns([1, 2])
    year = c1.selectbox("Fiscal year", sorted(s["fiscal_year"].unique(), reverse=True))
    section = c2.radio("Section", list(SECTION_LABELS), format_func=SECTION_LABELS.get, horizontal=True)
    rows = s[(s["fiscal_year"] == year) & (s["section"] == section)].sort_values("rank")
    if rows.empty:
        st.info("Section not extracted for this year or the previous one.")
    else:
        total = int(rows["n_new"].iloc[0])
        st.markdown(f"**{total} new sentences** in FY{year} vs. FY{year - 1}"
                    + (f" (showing first {len(rows)})" if total > len(rows) else ""))
        query = st.text_input("Filter (e.g. tariff, AI, cyber)", "")
        if query:
            rows = rows[rows["sentence"].str.contains(query, case=False, regex=False)]
        for sentence in rows["sentence"]:
            st.markdown(f"- {sentence}")
footer()

# Stock Predictor

[![tests](https://github.com/blav08/stock-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/blav08/stock-predictor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Can the annual reports of S&P 500 companies help pick stocks?**
An end-to-end, fully free and reproducible pipeline: SEC filings → fundamentals and 10-K text signals →
Monte Carlo DCF valuation → point-in-time factor backtest, explored through interactive Jupyter widgets.

> ⚠️ Educational / personal project. Not investment advice.

**▶ Live demo:** *add the Streamlit link here after deployment* – explore fundamentals, 10-K text changes,
the interactive Monte Carlo DCF and the backtest in the browser, no installation needed.

**Short answer from the backtest:** in US large caps (2011–2026) none of the tested signals is statistically
significant, and the composite score's modest edge turns out to be a sector tilt. The project is therefore a
**research and screening tool**, not a trading strategy – and it documents *why* (see [Results](#results)).

---

## Highlights

- **Point-in-time data, no look-ahead.** Every fundamental is stored *as first reported* with its 10-K filing date;
  the backtest only sees what was public at each month end (`pd.merge_asof`).
- **Survivorship bias addressed (and measured).** Historical S&P 500 membership since 2011, renamed tickers mapped,
  remaining gap quantified per year.
- **Messy real-world data handled explicitly:** inconsistent XBRL tags, split-adjusted EPS, multi-class shares,
  companies changing legal entity (ExxonMobil 2026), XBRL scale errors (McDonald's share count tagged in millions),
  table-of-contents vs. real section headings in 10-K HTML.
- **Text analysis grounded in research:** Loughran–McDonald finance dictionary and *Lazy Prices*-style
  year-over-year change, including a list of newly added risk sentences.
- **Monte Carlo DCF** with history-based priors and interactive sliders – a distribution of value instead of one number.
- **Honest evaluation:** quintiles, IC, sub-periods, trading costs and sector neutralisation; unit tests and CI.

## Screenshots

**Fundamentals from SEC XBRL** (split-adjusted EPS, margins, FCF):

![Fundamentals](docs/img/fundamentals.png)

**10-K text signals** – share of new sentences in *Risk Factors* and uncertainty-word density:

![Text signals](docs/img/text_signals.png)

**Monte Carlo DCF** – distribution of intrinsic value vs. price (sliders in the notebook / explorer):

![Monte Carlo DCF](docs/img/mc_dcf.png)

## Results

Monthly equal-weighted quintile portfolios of point-in-time S&P 500 members, Feb 2011 – Oct 2026,
~400 companies per month (figures from the first full run; re-running updates them).

![Backtest quintiles](docs/img/backtest_quintiles.png)

| Factor | Q1 → Q5 p.a. | Long-short p.a. | t-stat |
|---|---|---|---|
| Piotroski F-score | 13.7 % → 12.5 % | −1.5 % | −0.8 |
| Earnings yield | 13.4 % → 11.8 % | −1.5 % | −0.3 |
| FCF yield | 10.8 % → 13.7 % | +2.5 % | 1.1 |
| Monte Carlo DCF margin of safety | 9.7 % → 13.1 % | +3.1 % | 1.3 |
| Momentum 12-1 | 10.9 % → 13.5 % | −0.3 % | 0.3 |
| Composite (raw) | 11.8 % → 14.5 % | +2.1 % | 1.2 (IC t ≈ 2.0) |
| Composite (sector-neutral) | 13.1 % → 13.9 % | +0.3 % | 0.3 |

![Long-short](docs/img/backtest_longshort.png)

**Takeaways**
1. No single factor is significant (|t| < 2). FCF yield and the DCF margin of safety point the right way but do not
   hold in both halves of the sample.
2. The raw composite's edge comes from **sector bets** (cheap financials / energy); it vanishes after sector
   neutralisation and after ~10 bps trading costs.
3. Consistent with the literature: classic value / quality premia were weak in US large caps over this period.

## How it works

| Step | Module | Method |
|---|---|---|
| SEC access | `edgar.py` | rate-limited client (≤ 10 req/s), retries, gzip JSON cache |
| Universe | `universe.py`, `constituents.py` | current S&P 500 (Wikipedia, incl. CIK); historical membership from [fja05680/sp500](https://github.com/fja05680/sp500); ticker → CIK via Wikipedia, SEC list and a rename table |
| Fundamentals | `fundamentals.py` | XBRL `companyfacts`; annual 10-K values only; priority list of tags per metric; *as first reported* + filing date; split adjustment; share counts cross-checked against net income / EPS |
| Text | `text.py` | Item 1A / Item 7 extraction (longest span between headings, title fallback); Loughran–McDonald sentiment; cosine / Jaccard similarity; new sentences via fuzzy containment |
| Valuation | `valuation_mc.py`, `valuation_ui.py` | two-stage DCF (high growth → fade → Gordon), 10k vectorised paths, sensitivity grid, ipywidgets UI |
| Factors | `factors.py` | Piotroski F-score, gross profitability, earnings / FCF yield, growth, momentum 12-1, DCF margin of safety, text change; percentile-rank composite (raw / sector-neutral) |
| Backtest | `backtest.py` | monthly quintiles, long-short, IC, turnover, trading costs |

## Getting started (Windows, PowerShell)

```powershell
git clone https://github.com/blav08/stock-predictor.git
cd stock-predictor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .              # makes `import stockpred` work in notebooks
copy .env.example .env        # fill in your e-mail for the SEC User-Agent (required by SEC)
jupyter lab
```

Run the notebooks in order (all downloads are cached in `data/`, which is not tracked by git):

| Notebook | What it does | First run |
|---|---|---|
| `01_build_dataset` | top-50 universe, fundamentals, data-quality check | ~5 min |
| `02_text_analysis` | 10-K Risk Factors + MD&A → sentiment, similarity, new sentences | ~30–60 min |
| `03_full_universe` | historical S&P 500 members → fundamentals, prices, F-score, DCF values (~600 companies) | ~20–30 min |
| `04_mc_valuation` | Monte Carlo DCF walkthrough, sliders, universe screen | seconds |
| `05_scoring_backtest` | factor backtest, robustness, today's ranking | ~1 min |
| `10_explorer` | interactive dashboard: company, compare, text, valuation, snapshot | seconds |

All of this is also available as a [web app](#web-app-streamlit).

`python scripts/make_readme_figures.py` regenerates the images above; `pytest` runs the unit tests.

## Web app (Streamlit)

`app/` is a read-only web version of the explorer. It does **not** run the pipeline – it reads a small committed
snapshot (`app_data/`, ~3 MB of parquet files) exported from the notebook results.

```powershell
python scripts/build_app_snapshot.py      # after notebooks 01–05; refreshes app_data/ (parts: companies text backtest)
streamlit run app/streamlit_app.py        # local preview at http://localhost:8501
```

| Page | Content |
|---|---|
| Overview | key findings, what the project does |
| Company fundamentals | ~490 current S&P 500 members: 15 years of XBRL fundamentals, peer comparison |
| 10-K text signals | top 50: sentiment, YoY change, newly added Risk Factors / MD&A sentences with a search filter |
| Monte Carlo DCF | sliders for every assumption, value distribution, sensitivity heatmap |
| Factor backtest | quintile results, cumulative long-short, IC |
| Today's ranking | latest raw and sector-neutral composite ranking |

**Deploy (free, Streamlit Community Cloud):** share.streamlit.io → *Create app* → repository `blav08/stock-predictor`,
branch `main`, main file `app/streamlit_app.py` → *Deploy*. Dependencies come from `app/requirements.txt`.
Public apps are unlimited on the free tier; an app sleeps after 12 h without visits and wakes on the next one.

## Known limitations

- **Survivorship gap:** acquired / bankrupt companies have no free price data – ~72 % of 2011 member-months are
  covered, ~97 % in 2025. Sectors and the "financial" flag come from *today's* GICS data.
- **Dictionary sentiment** ignores context and negation; Risk Factors are mostly boilerplate (change > level).
- **DCF:** not meaningful for banks / insurers; FCF margin is depressed in heavy-investment phases (use the *net margin*
  basis); net cash ignores short-term debt and leases; history-based defaults extrapolate the past.
- XBRL tagging differs between companies – check the coverage tables before trusting a chart.
- **10-K sections in Exhibit 13:** some companies (Wells Fargo, IBM's MD&A, Costco, GE) put the annual report in an exhibit
  instead of the main 10-K document – their sections are not extracted (overall extraction rate ~91 %).
- `yfinance` is an unofficial API and may break or rate-limit.

## Roadmap

- SIC-based sectors and financial flags for companies that left the index
- Text features for the full historical universe; FinBERT / embeddings
- Optional LLM extraction of guidance and new risks (Claude Haiku, diff-only + Batch API)
- Newey–West t-statistics, sector- and size-neutral portfolios

## Data sources & licences

- [SEC EDGAR](https://www.sec.gov/edgar) – XBRL company facts and 10-K filings (public domain)
- [Wikipedia – List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) (CC BY-SA)
- [fja05680/sp500](https://github.com/fja05680/sp500) – historical S&P 500 membership (MIT)
- [Loughran–McDonald Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) via `pysentiment2` (MIT)
- [yfinance](https://github.com/ranaroussi/yfinance) – prices, splits, market cap fallback (Yahoo Finance terms apply)

**References:** Loughran & McDonald (2011), *When Is a Liability Not a Liability?*, J. of Finance ·
Cohen, Malloy & Nguyen (2020), *Lazy Prices*, J. of Finance · Piotroski (2000), *Value Investing*, J. of Accounting Research ·
Novy-Marx (2013), *The Other Side of Value*, J. of Financial Economics · Jegadeesh & Titman (1993), J. of Finance.

## Licence

MIT – see [LICENSE](LICENSE).

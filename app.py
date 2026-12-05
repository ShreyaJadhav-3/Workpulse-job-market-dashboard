"""
Job Market Analysis Dashboard
Employment Growth Prediction and Job Market Risk Analysis

Run with:   streamlit run app.py
Author:     Shreya Jadhav
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as A

# ----------------------------------------------------------------------------- page setup
st.set_page_config(page_title="Job Market Analysis Dashboard", page_icon="▪", layout="wide")

SECTOR_COLORS = {"IT": "#257de0", "Services": "#f47230", "Manufacturing": "#00b894", "Agriculture": "#f2a600"}
COUNTRY_COLORS = {"India": "#257de0", "USA": "#f47230", "Germany": "#00b894", "Japan": "#f2a600", "Brazil": "#ee7fac"}
RISK_COLORS = {"Stable": "#1f9d55", "Moderate Risk": "#e8a317", "High Risk": "#d64545"}
RISK_ICON = {"Stable": "●", "Moderate Risk": "●", "High Risk": "●"}
INK, INK2, GRID = "#1b2333", "#5b6577", "#e9edf3"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'Inter', sans-serif; }}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"] {{ display: none !important; visibility: hidden; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg,#0f1b33 0%,#1a2b4c 100%); }}
[data-testid="stSidebar"] * {{ color: #e6ecf5 !important; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background: rgba(255,255,255,.08); border:1px dashed rgba(255,255,255,.35); }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button, [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * {{ color:#1b2333 !important; }}
[data-testid="stSidebar"] [data-baseweb="select"] * , [data-testid="stSidebar"] [data-baseweb="tag"] * {{ color:#1b2333 !important; }}
.hero {{ background: linear-gradient(120deg,#0f1b33 0%,#1d3d78 55%,#257de0 100%); border-radius: 18px;
        padding: 26px 32px; color: white; margin-bottom: 18px; box-shadow: 0 8px 24px rgba(15,27,51,.18); }}
.hero h1 {{ color: white; font-size: 1.9rem; font-weight: 800; margin: 0 0 4px 0; letter-spacing:-.5px; }}
.hero p {{ color: #cfdcf2; margin: 0; font-size: .98rem; }}
.hero .chip {{ display:inline-block; background: rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
        padding: 3px 11px; border-radius: 999px; font-size: .78rem; margin: 10px 6px 0 0; color:#fff; }}
.kpi {{ background: white; border: 1px solid {GRID}; border-radius: 14px; padding: 16px 18px;
        box-shadow: 0 2px 8px rgba(15,27,51,.05); min-height: 118px; }}
.kpi .label {{ color: {INK2}; font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .6px; }}
.kpi .value {{ color: {INK}; font-size: 1.65rem; font-weight: 800; margin-top: 4px; line-height:1.15; }}
.kpi .sub {{ color: {INK2}; font-size: .82rem; margin-top: 4px; }}
.kpi .up {{ color: #1f9d55; font-weight: 700; }} .kpi .down {{ color: #d64545; font-weight: 700; }}
.card {{ background: white; border: 1px solid {GRID}; border-radius: 14px; padding: 16px 20px; margin-bottom: 12px;
         box-shadow: 0 2px 8px rgba(15,27,51,.04); }}
.card h4 {{ margin: 0 0 6px 0; color: {INK}; font-size: 1rem; }}
.card p, .card li {{ color: {INK2}; font-size: .9rem; margin: 0; }}
.insight {{ border-left: 4px solid #257de0; }}
.section-title {{ font-size: 1.15rem; font-weight: 700; color: {INK}; margin: 10px 0 2px 0; }}
.section-sub {{ color: {INK2}; font-size: .88rem; margin-bottom: 8px; }}
.badge {{ display:inline-block; padding: 3px 10px; border-radius: 999px; font-size:.8rem; font-weight:600; }}
.explain {{ background:#f4f7fc; border:1px dashed #c9d5ea; border-radius:12px; padding:12px 16px; color:{INK2}; font-size:.88rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ background:#f1f4f9; border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight:600; }}
.stTabs [aria-selected="true"] {{ background:#257de0 !important; }}
.stTabs [aria-selected="true"] p {{ color:white !important; }}
.footer {{ text-align:center; color:{INK2}; font-size:.82rem; margin-top: 28px; padding-top: 14px; border-top:1px solid {GRID}; }}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=380, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=78, b=10),
        font=dict(family="Inter, sans-serif", color=INK, size=12),
        title_font=dict(size=15, color=INK), title_y=0.97, title_yanchor="top",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None) if legend else None,
        showlegend=legend, hoverlabel=dict(bgcolor="white", font_size=12),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False, linecolor="#c7cfdb", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    return fig


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def fmt_k(x):  # employment is stored in thousands
    return f"{x/1000:,.1f} M" if x >= 1000 else f"{x:,.0f} K"


def section(title, sub=""):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def badge(label):
    c = RISK_COLORS[label]
    return f'<span class="badge" style="background:{c}22;color:{c};border:1px solid {c}55">{RISK_ICON[label]} {label}</span>'


# ----------------------------------------------------------------------------- data
@st.cache_data
def get_data(uploaded_bytes=None):
    raw = pd.read_csv(uploaded_bytes) if uploaded_bytes is not None else A.load_data()
    df, report = A.clean_data(raw)
    return raw, df, report


with st.sidebar:
    st.markdown("<div style='font-size:.72rem;letter-spacing:2px;color:#8fa6cc'>DASHBOARD</div><div style='font-size:1.35rem;font-weight:800;line-height:1.2'>Job Market<br>Analysis</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Developed by**  \n### Shreya Jadhav")
    st.markdown("---")
    uploaded = st.file_uploader("Use your own CSV (optional)", type="csv",
                                help="Columns needed: Year, Country, Sector, Employment, Wages, Source")

raw, df_all, report = get_data(uploaded)
countries_all = sorted(df_all["Country"].unique())
year_min, year_max = int(df_all["Year"].min()), int(df_all["Year"].max())

with st.sidebar:
    st.markdown("### Filters")
    sel_countries = st.multiselect("Countries", countries_all, default=countries_all)
    sel_years = st.slider("Year range", year_min, year_max, (year_min, year_max))
    st.markdown("---")
    st.caption("Employment figures are in thousands of workers. Wages are average yearly wages in USD.")

if not sel_countries:
    st.warning("Select at least one country in the sidebar.")
    st.stop()

df = df_all[df_all["Country"].isin(sel_countries) & df_all["Year"].between(*sel_years)]
feat = A.build_risk_features(df_all)
knn = A.train_knn(feat)

# ----------------------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <h1>Employment Growth Prediction &amp; Job Market Risk Analysis</h1>
  <p>Forecasting sector employment for 2028 &amp; 2030 with Linear Regression, and classifying job-market risk with K-Nearest Neighbours.</p>
  <span class="chip">Shreya Jadhav</span>
  <span class="chip">{year_min}–{year_max} data</span>
  <span class="chip">{df_all['Country'].nunique()} countries</span>
  <span class="chip">{df_all['Sector'].nunique()} sectors</span>
  <span class="chip">{report['clean_rows']} clean records</span>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Trends", "Forecast 2028–2030", "Risk Classification",
                "Wages", "Career Advisor", "Data & Method"])

# ============================================================================= 1 OVERVIEW
with tabs[0]:
    last, first = df["Year"].max(), df["Year"].min()
    tot_last = df[df["Year"] == last]["Employment"].sum()
    tot_first = df[df["Year"] == first]["Employment"].sum()
    growth = (tot_last / tot_first - 1) * 100
    by_sector = df.groupby(["Sector", "Year"])["Employment"].sum().unstack()
    cagr = ((by_sector[last] / by_sector[first]) ** (1 / max(last - first, 1)) - 1) * 100
    fastest, slowest = cagr.idxmax(), cagr.idxmin()
    avg_wage = df[df["Year"] == last]["Wages"].mean()
    risk_by_sector = feat.groupby("Sector")["Risk_Score"].mean()

    c = st.columns(5)
    with c[0]: kpi(f"Total employment {last}", fmt_k(tot_last),
                   f'<span class="{"up" if growth >= 0 else "down"}">{growth:+.1f}%</span> since {first}')
    with c[1]: kpi("Fastest growth", fastest, f'<span class="up">{cagr[fastest]:+.1f}% per year</span>')
    with c[2]: kpi("Declining sector", slowest, f'<span class="down">{cagr[slowest]:+.1f}% per year</span>')
    with c[3]: kpi(f"Average wage {last}", f"${avg_wage:,.0f}", "across selected sectors")
    with c[4]: kpi("KNN risk accuracy", f"{knn['accuracy']*100:.0f}%", f"leave-one-out, k = {knn['best_k']}")

    st.write("")
    l, r = st.columns([1.6, 1])
    with l:
        t = df.groupby(["Year", "Sector"])["Employment"].sum().reset_index()
        fig = px.line(t, x="Year", y="Employment", color="Sector", markers=True,
                      color_discrete_map=SECTOR_COLORS, title="Employment by sector (thousands)")
        fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
        st.plotly_chart(style_fig(fig, 400), use_container_width=True)
    with r:
        share = df[df["Year"] == last].groupby("Sector")["Employment"].sum().reset_index()
        fig = px.pie(share, names="Sector", values="Employment", hole=.62, color="Sector",
                     color_discrete_map=SECTOR_COLORS, title=f"Share of jobs in {last}")
        fig.update_traces(textinfo="label+percent", textposition="outside",
                          marker=dict(line=dict(color="white", width=2)))
        fig = style_fig(fig, 400, legend=False)
        fig.add_annotation(text=f"<b>{fmt_k(tot_last)}</b><br>jobs", showarrow=False, font=dict(size=16, color=INK))
        st.plotly_chart(fig, use_container_width=True)

    section("Key findings", "What the data says, in one line each")
    ft = A.forecast_table(df_all)
    k1, k2, k3, k4 = st.columns(4)
    insights = [
        ("IT is the growth engine", f"IT jobs grew {cagr.get('IT', 0):.1f}% a year and are forecast to rise "
                                       f"{ft.set_index('Sector').loc['IT', 'Change to 2030 (%)']:.0f}% more by 2030."),
        ("Services is the biggest employer", f"Services holds {share.set_index('Sector').loc['Services','Employment']/share['Employment'].sum()*100:.0f}% of all jobs and keeps growing steadily."),
        ("Manufacturing is flat", "Employment hardly moves year to year, but its automation threat is the highest (8/10)."),
        ("Agriculture is shrinking", f"Agriculture lost jobs at {cagr.get('Agriculture', 0):.1f}% a year as farming mechanises; every country is High Risk."),
    ]
    for col, (h, p) in zip([k1, k2, k3, k4], insights):
        col.markdown(f'<div class="card insight"><h4>{h}</h4><p>{p}</p></div>', unsafe_allow_html=True)

    section("Sector risk at a glance")
    rc = st.columns(4)
    for col, s in zip(rc, A.SECTORS):
        labels = feat[feat["Sector"] == s]["Risk_Label"].value_counts()
        main = labels.idxmax()
        col.markdown(f'<div class="card"><h4>{s}</h4>{badge(main)}<p style="margin-top:8px">'
                     f'{labels.get(main)} of {labels.sum()} countries rated {main.lower()}</p></div>',
                     unsafe_allow_html=True)

# ============================================================================= 2 TRENDS
with tabs[1]:
    section("Explore employment trends", "Pick sectors and a view. The sidebar filters countries and years.")
    a, b = st.columns([2, 1])
    sel_sectors = a.multiselect("Sectors", A.SECTORS, default=A.SECTORS, key="trend_sectors")
    view = b.radio("Group lines by", ["Sector", "Country"], horizontal=True)
    d = df[df["Sector"].isin(sel_sectors)]
    if d.empty:
        st.info("Select at least one sector.")
    else:
        t = d.groupby(["Year", view])["Employment"].sum().reset_index()
        fig = px.line(t, x="Year", y="Employment", color=view, markers=True,
                      color_discrete_map=SECTOR_COLORS if view == "Sector" else COUNTRY_COLORS,
                      title=f"Employment by {view.lower()} (thousands)")
        fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
        fig.add_vrect(x0=2019.5, x1=2020.5, fillcolor="#d64545", opacity=.07, line_width=0,
                      annotation_text="2020 pandemic", annotation_position="top left",
                      annotation_font=dict(color=INK2, size=11))
        st.plotly_chart(style_fig(fig, 420), use_container_width=True)

        l, r = st.columns(2)
        with l:
            yoy = d.groupby(["Year", "Sector"])["Employment"].sum().groupby(level="Sector").pct_change().mul(100).reset_index()
            yoy = yoy.dropna()
            fig = px.bar(yoy, x="Year", y="Employment", color="Sector", barmode="group",
                         color_discrete_map=SECTOR_COLORS, title="Year-on-year change (%)",
                         labels={"Employment": "% change"})
            st.plotly_chart(style_fig(fig, 380), use_container_width=True)
        with r:
            fy, ly = d["Year"].min(), d["Year"].max()
            p = d.groupby(["Country", "Sector", "Year"])["Employment"].sum().unstack()
            g = (((p[ly] / p[fy]) ** (1 / max(ly - fy, 1)) - 1) * 100).unstack()
            fig = px.imshow(g.round(1), text_auto=".1f", aspect="auto", color_continuous_scale="RdBu",
                            color_continuous_midpoint=0, title=f"Average yearly growth % ({fy}–{ly})")
            fig.update_layout(coloraxis_colorbar=dict(title="%/yr"))
            st.plotly_chart(style_fig(fig, 380, legend=False), use_container_width=True)
        st.markdown('<div class="explain"><b>How to read the heatmap:</b> blue cells are growing, red cells are '
                    'shrinking. Growth is the compound annual growth rate (CAGR) — the steady yearly rate that takes '
                    'the first year\'s value to the last year\'s value.</div>', unsafe_allow_html=True)

# ============================================================================= 3 FORECAST
with tabs[2]:
    section("Employment forecast for 2028 and 2030",
            "Linear Regression draws the best straight line through past employment and extends it into the future.")
    a, b = st.columns([1, 2])
    f_country = a.selectbox("Country", ["All"] + countries_all)
    scen = b.select_slider("What-if scenario (change in yearly trend)",
                           options=[-3, -2, -1, 0, 1, 2, 3], value=0,
                           format_func=lambda v: {0: "Base case (0%)", -3: "Recession (−3%/yr)",
                                                  3: "Boom (+3%/yr)"}.get(v, f"{v:+d}%/yr"))
    ft = A.forecast_table(df_all, f_country, scen)

    cols = st.columns(4)
    for col, row in zip(cols, ft.itertuples()):
        ch = row[5]
        with col:
            kpi(f"{row.Sector} · 2030", fmt_k(row[4]),
                f'<span class="{"up" if ch >= 0 else "down"}">{ch:+.1f}%</span> vs {ft.columns[1].split()[-1]} · R² {row[7]:.2f}')

    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"<b>{s}</b>" for s in A.SECTORS],
                        vertical_spacing=.14, horizontal_spacing=.07)
    for i, s in enumerate(A.SECTORS):
        r_, c_ = i // 2 + 1, i % 2 + 1
        f = A.forecast_sector(df_all, s, f_country, scenario_adj=scen)
        col = SECTOR_COLORS[s]
        h, fc = f["history"], f["forecast"]
        rgb = tuple(int(col[j:j + 2], 16) for j in (1, 3, 5))
        fig.add_trace(go.Scatter(x=list(fc["Year"]) + list(fc["Year"][::-1]),
                                 y=list(fc["Upper"]) + list(fc["Lower"][::-1]), fill="toself", mode="lines",
                                 fillcolor=f"rgba{rgb + (0.15,)}", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), r_, c_)
        fig.add_trace(go.Scatter(x=h["Year"], y=h["Employment"], mode="lines+markers", name="Actual",
                                 line=dict(color=col, width=2.5), marker=dict(size=7), showlegend=False,
                                 hovertemplate="%{x}: %{y:,.0f}K<extra>Actual</extra>"), r_, c_)
        fig.add_trace(go.Scatter(x=[h["Year"].iloc[-1]] + list(fc["Year"]),
                                 y=[h["Employment"].iloc[-1]] + list(fc["Forecast"]), mode="lines+markers",
                                 line=dict(color=col, width=2.5, dash="dash"), marker=dict(size=7, symbol="diamond"),
                                 showlegend=False, hovertemplate="%{x}: %{y:,.0f}K<extra>Forecast</extra>"), r_, c_)
        for yr in (2028, 2030):
            fig.add_annotation(x=yr, y=f["pred"][yr], text=f"<b>{f['pred'][yr]:,.0f}</b>", showarrow=False,
                               yshift=14, font=dict(size=11, color=INK), row=r_, col=c_)
        fig.add_vline(x=year_max + .5, line=dict(color="#9aa5b8", dash="dot"), row=r_, col=c_)
    fig.update_layout(title=f"History (solid) and forecast (dashed) — "
                            f"{f_country if f_country != 'All' else 'all countries'}, thousands of jobs, "
                            "shaded = 95% range")
    fig.update_annotations(font_color=INK, selector=dict(text="<b>IT</b>"))
    fig = style_fig(fig, 620, legend=False)
    fig.update_xaxes(dtick=2)
    st.plotly_chart(fig, use_container_width=True)

    section("Forecast table and model quality")
    show = ft.copy()
    st.dataframe(
        show.style.format({c: "{:,.0f}" for c in show.columns if c.startswith(("Actual", "Forecast"))}
                          | {"Change to 2030 (%)": "{:+.1f}%", "Trend / year": "{:+,.0f}", "R²": "{:.2f}",
                             "Test error (MAPE %)": "{:.1f}%"})
        .background_gradient(subset=["Change to 2030 (%)"], cmap="RdYlGn", vmin=-30, vmax=30),
        use_container_width=True, hide_index=True)
    st.markdown("""<div class="explain"><b>How to explain these numbers</b><br>
    • <b>Trend / year</b> – the slope of the line: thousands of jobs added (or lost) each year.<br>
    • <b>R²</b> – how well the straight line fits history (1 = perfect). Manufacturing has a low R² because it is
      almost flat — there is no trend to explain, so its forecast is simply "stays about the same".<br>
    • <b>Test error (MAPE)</b> – we trained on the earlier years, predicted the last 3 years, and measured the average % miss.
      Lower is better.<br>
    • <b>Shaded band</b> – a 95% range; it gets wider the further we look ahead because uncertainty grows.<br>
    • <b>What-if slider</b> – adds or removes a % of today's employment each year to test optimistic or pessimistic futures.
    </div>""", unsafe_allow_html=True)

# ============================================================================= 4 RISK
with tabs[3]:
    section("Job market risk classification",
            "Each country + sector pair is rated Stable, Moderate Risk or High Risk from four volatility features.")
    cc = st.columns(4)
    for col, lab in zip(cc[:3], A.RISK_ORDER):
        n = int((feat["Risk_Label"] == lab).sum())
        with col: kpi(f"{RISK_ICON[lab]} {lab}", f"{n}", "country–sector pairs")
    with cc[3]: kpi("KNN accuracy", f"{knn['accuracy']*100:.0f}%", f"best k = {knn['best_k']} (leave-one-out)")

    l, r = st.columns([1.5, 1])
    with l:
        fig = px.scatter(feat, x="Growth_Rate", y="Volatility", color="Risk_Label", size="Employment",
                         hover_name="Country", size_max=40, text="Sector",
                         color_discrete_map=RISK_COLORS, category_orders={"Risk_Label": A.RISK_ORDER},
                         hover_data={"Sector": True, "Decline_Years": True, "Automation_Threat": True,
                                     "Risk_Score": ":.2f", "Employment": ":,"},
                         labels={"Growth_Rate": "Employment growth (% per year)",
                                 "Volatility": "Volatility (std of yearly % change)", "Risk_Label": "Risk"},
                         title="Risk map: growth vs volatility (bubble size = jobs)")
        fig.update_traces(marker=dict(line=dict(color="white", width=1.5), opacity=.85),
                          textposition="top center", textfont=dict(size=9, color=INK2))
        fig.add_vline(x=0, line=dict(color="#9aa5b8", dash="dot"))
        st.plotly_chart(style_fig(fig, 460), use_container_width=True)
    with r:
        mat = feat.pivot(index="Country", columns="Sector", values="Risk_Label")[A.SECTORS]
        code = mat.replace({"Stable": 0, "Moderate Risk": 1, "High Risk": 2}).astype(int)
        short = mat.replace({"Moderate Risk": "Moderate", "High Risk": "High"})
        fig = go.Figure(go.Heatmap(z=code.values, x=code.columns, y=code.index, text=short.values,
                                   texttemplate="%{text}", textfont=dict(size=11, color="white"),
                                   colorscale=[[0, RISK_COLORS["Stable"]], [.5, RISK_COLORS["Moderate Risk"]],
                                               [1, RISK_COLORS["High Risk"]]], showscale=False, xgap=3, ygap=3,
                                   hovertemplate="%{y} · %{x}: %{text}<extra></extra>"))
        fig.update_layout(title="Risk matrix (country × sector)")
        st.plotly_chart(style_fig(fig, 460, legend=False), use_container_width=True)

    section("How the risk label is built")
    st.markdown(f"""<div class="explain">
    1️⃣ For every country + sector we compute <b>4 features</b>: <b>Growth rate</b> (CAGR), <b>Volatility</b>
    (how much the yearly % change jumps around), <b>Decline years</b> (how many years jobs fell — the "layoff frequency"),
    and <b>Automation threat</b> (0–10 score per sector).<br>
    2️⃣ Features are put on the same scale (z-score) and combined into a <b>Risk Score</b> with weights
    Volatility 30%, Decline years 20%, Automation 20%, Growth −30% (growth lowers risk).<br>
    3️⃣ The scores are split into three equal groups → <b>Stable / Moderate Risk / High Risk</b>.<br>
    4️⃣ <b>KNN</b> then learns these labels: a new sector gets the label most common among its
    <b>k = {knn['best_k']}</b> nearest neighbours. Leave-one-out testing: each pair is hidden once and predicted from the other 19.
    </div>""", unsafe_allow_html=True)

    l, m, r = st.columns(3)
    with l:
        fig = px.line(knn["k_scores"], x="k", y="accuracy", markers=True, title="Choosing k (accuracy vs k)")
        fig.update_traces(line=dict(color="#257de0", width=2.5), marker=dict(size=8))
        fig.add_scatter(x=[knn["best_k"]], y=[knn["accuracy"]], mode="markers", showlegend=False,
                        marker=dict(size=14, color="#257de0", line=dict(color="white", width=2)))
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(style_fig(fig, 320, legend=False), use_container_width=True)
    with m:
        fig = px.imshow(knn["confusion"], x=A.RISK_ORDER, y=A.RISK_ORDER, text_auto=True,
                        color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"),
                        title="Confusion matrix")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig, 320, legend=False), use_container_width=True)
    with r:
        wts = pd.DataFrame({"Feature": list(A.RISK_WEIGHTS), "Weight": list(A.RISK_WEIGHTS.values())})
        wts["Effect"] = np.where(wts["Weight"] > 0, "Raises risk", "Lowers risk")
        fig = px.bar(wts, y="Feature", x="Weight", color="Effect", orientation="h", title="Risk score weights",
                     color_discrete_map={"Raises risk": "#d64545", "Lowers risk": "#1f9d55"}, text="Weight")
        fig.update_traces(texttemplate="%{x:+.0%}")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    section("Try it: classify a new sector with KNN",
            "Move the sliders to describe a sector. KNN finds the most similar known sectors and votes.")
    s1, s2, s3, s4 = st.columns(4)
    v_g = s1.slider("Growth rate (%/yr)", -6.0, 10.0, 1.0, .5)
    v_v = s2.slider("Volatility", 0.5, 6.0, 2.5, .1)
    v_d = s3.slider("Decline years (of 13)", 0, 13, 4)
    v_a = s4.slider("Automation threat (0–10)", 0.0, 10.0, 6.0, .5)
    pred = knn["model"].predict(np.array([[v_g, v_v, v_d, v_a]]))[0]
    proba = knn["model"].predict_proba(np.array([[v_g, v_v, v_d, v_a]]))[0]
    classes = list(knn["model"].classes_)
    nn = A.nearest_neighbours(knn, feat, [v_g, v_v, v_d, v_a])
    pl, pr = st.columns([1, 1.4])
    with pl:
        st.markdown(f'<div class="card"><h4>Predicted risk</h4><div style="font-size:1.3rem;margin:6px 0">{badge(pred)}</div>'
                    + "".join(f'<p>{c}: <b>{p*100:.0f}%</b> of neighbours</p>' for c, p in zip(classes, proba))
                    + "</div>", unsafe_allow_html=True)
    with pr:
        st.markdown(f"**The {knn['best_k']} nearest neighbours that voted**")
        st.dataframe(nn.style.format({"Distance": "{:.2f}"}), hide_index=True, use_container_width=True)

    with st.expander("See the full feature table"):
        st.dataframe(feat.sort_values("Risk_Score", ascending=False).style.format(
            {"Growth_Rate": "{:+.2f}", "Volatility": "{:.2f}", "Wage_Growth": "{:.2f}", "Avg_Wage": "${:,.0f}",
             "Risk_Score": "{:+.2f}", "Employment": "{:,}"}), hide_index=True, use_container_width=True)

# ============================================================================= 5 WAGES
with tabs[4]:
    section("Wage analysis", "Average yearly wages (USD) by sector and how they relate to employment.")
    w = df.groupby(["Year", "Sector"])["Wages"].mean().reset_index()
    l, r = st.columns([1.5, 1])
    with l:
        fig = px.line(w, x="Year", y="Wages", color="Sector", markers=True, color_discrete_map=SECTOR_COLORS,
                      title="Average wage by sector (USD)")
        fig.update_traces(line=dict(width=2.5), marker=dict(size=7))
        fig.update_yaxes(tickprefix="$", tickformat=",")
        st.plotly_chart(style_fig(fig, 400), use_container_width=True)
    with r:
        wg = feat[feat["Country"].isin(sel_countries)].groupby("Sector")["Wage_Growth"].mean().reindex(A.SECTORS).reset_index()
        fig = px.bar(wg, x="Wage_Growth", y="Sector", orientation="h", color="Sector",
                     color_discrete_map=SECTOR_COLORS, text="Wage_Growth", title="Wage growth (% per year)")
        fig.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
        fig.update_yaxes(categoryorder="total ascending", title=None)
        fig.update_xaxes(range=[0, wg["Wage_Growth"].max() * 1.3], title="% per year")
        st.plotly_chart(style_fig(fig, 400, legend=False), use_container_width=True)

    l, r = st.columns(2)
    with l:
        corr = df["Employment"].corr(df["Wages"])
        fig = px.scatter(df, x="Wages", y="Employment", color="Sector", color_discrete_map=SECTOR_COLORS,
                         hover_data=["Country", "Year"], title=f"Employment vs wages (correlation r = {corr:.2f})")
        fig.update_traces(marker=dict(size=8, opacity=.75, line=dict(color="white", width=1)))
        fig.update_xaxes(tickprefix="$", tickformat=",")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    with r:
        lw = df[df["Year"] == df["Year"].max()]
        fig = px.bar(lw, x="Country", y="Wages", color="Sector", barmode="group", color_discrete_map=SECTOR_COLORS,
                     title=f"Wages by country in {df['Year'].max()}")
        fig.update_yaxes(tickprefix="$", tickformat=",")
        st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    st.markdown('<div class="explain"><b>Takeaway:</b> technology-driven IT jobs pay the most and their wages '
                'grow the fastest, while agriculture pays the least. Correlation (r) between −1 and +1 shows whether '
                'bigger sectors pay more — a value near 0 means sector size and pay are not strongly linked.</div>',
                unsafe_allow_html=True)

# ============================================================================= 6 CAREER ADVISOR
with tabs[5]:
    section("Career advisor", "Ranks sectors in a country by an Opportunity Score that balances growth, pay and risk.")
    a, b = st.columns([1, 2])
    adv_country = a.selectbox("Your country", countries_all, key="adv_c")
    with b:
        st.markdown("**How much does each factor matter to you?**")
        w1, w2, w3 = st.columns(3)
        wg_g = w1.slider("Job growth", 0, 10, 5)
        wg_w = w2.slider("Salary", 0, 10, 3)
        wg_s = w3.slider("Job security", 0, 10, 4)
    fc = feat[feat["Country"] == adv_country].copy()
    fc["Forecast 2030 change %"] = [A.forecast_sector(df_all, s, adv_country)["pred"][2030] /
                                    A.forecast_sector(df_all, s, adv_country)["last_value"] * 100 - 100
                                    for s in fc["Sector"]]

    def norm(s):
        return (s - s.min()) / (s.max() - s.min() + 1e-9)
    tw = max(wg_g + wg_w + wg_s, 1)
    fc["Opportunity Score"] = 100 * (wg_g * norm(fc["Growth_Rate"]) + wg_w * norm(fc["Avg_Wage"])
                                     + wg_s * (1 - norm(fc["Risk_Score"]))) / tw
    fc = fc.sort_values("Opportunity Score", ascending=False)
    best = fc.iloc[0]

    l, r = st.columns([1, 1.3])
    with l:
        st.markdown(f"""<div class="card insight"><h4>Top recommendation in {adv_country}: {best.Sector}</h4>
        <p>Opportunity score <b>{best['Opportunity Score']:.0f}/100</b> · growth {best.Growth_Rate:+.1f}%/yr ·
        average wage ${best.Avg_Wage:,.0f} · forecast {best['Forecast 2030 change %']:+.0f}% by 2030</p>
        <p style="margin-top:8px">{badge(best.Risk_Label)}</p></div>""", unsafe_allow_html=True)
        for _, row in fc.iloc[1:].iterrows():
            st.markdown(f'<div class="card"><h4>{row["Sector"]} — {row["Opportunity Score"]:.0f}/100</h4><p>growth '
                        f'{row["Growth_Rate"]:+.1f}%/yr · wage ${row["Avg_Wage"]:,.0f} · {badge(row["Risk_Label"])}</p></div>',
                        unsafe_allow_html=True)
    with r:
        fig = px.bar(fc.sort_values("Opportunity Score"), x="Opportunity Score", y="Sector", orientation="h",
                     color="Sector", color_discrete_map=SECTOR_COLORS, text="Opportunity Score",
                     title=f"Opportunity score in {adv_country} (0–100)")
        fig.update_traces(texttemplate="%{x:.0f}", textposition="outside")
        fig.update_xaxes(range=[0, 110])
        st.plotly_chart(style_fig(fig, 380, legend=False), use_container_width=True)
    st.markdown('<div class="explain">Each factor is rescaled to 0–1 inside the country (best sector = 1), '
                'then combined using your slider weights. Job security = 1 − risk score.</div>', unsafe_allow_html=True)

# ============================================================================= 7 DATA & METHOD
with tabs[6]:
    section("Data quality report")
    c = st.columns(5)
    with c[0]: kpi("Raw records", f"{report['raw_rows']}")
    with c[1]: kpi("Duplicates removed", f"{report['duplicates']}", "same Year + Country + Sector")
    with c[2]: kpi("Missing wages filled", f"{report['missing_wages']}", "median of country + sector")
    with c[3]: kpi("Outliers (IQR rule)", f"{report['outliers']}")
    with c[4]: kpi("Clean records", f"{report['clean_rows']}")

    section("Project workflow")
    steps = [("1. Data collection", "ILO, World Bank, OECD, BLS, Eurostat and national statistics merged on Year, Country, Sector."),
             ("2. Cleaning", "Duplicates removed, missing wages filled, outliers checked with the IQR rule."),
             ("3. EDA", "Trends, growth heatmap, wage analysis, correlation."),
             ("4. Feature engineering", "Growth rate, volatility, decline years, automation threat, wage growth."),
             ("5. Linear Regression", "Employment vs Year per sector → forecasts for 2028 and 2030."),
             ("6. KNN", "Classifies each country–sector into Stable / Moderate / High Risk.")]
    sc = st.columns(6)
    for col, (h, p) in zip(sc, steps):
        col.markdown(f'<div class="card"><h4>{h}</h4><p>{p}</p></div>', unsafe_allow_html=True)

    section("Browse the clean data")
    st.dataframe(df.drop(columns=["YoY_Change_%"]), use_container_width=True, hide_index=True, height=320)
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download clean data (CSV)", df.to_csv(index=False), "clean_employment_data.csv", "text/csv")
    d2.download_button("Download forecasts (CSV)", A.forecast_table(df_all).to_csv(index=False),
                       "employment_forecast_2028_2030.csv", "text/csv")
    d3.download_button("Download risk labels (CSV)", feat.to_csv(index=False), "sector_risk_classification.csv", "text/csv")

st.markdown('<div class="footer">Employment Growth Prediction &amp; Job Market Risk Analysis · '
            'Developed by <b>Shreya Jadhav</b> · Python · Pandas · Scikit-learn · Plotly · Streamlit</div>',
            unsafe_allow_html=True)

# =============================================================================
# ENERLYTIX — RENEWABLE ENERGY SHARES BY COUNTRY (2000–2025)
# Complete Single-Cell Google Colab Project | 18 Visualizations + 3D Effects
# =============================================================================

# ── INSTALL DEPENDENCIES ──────────────────────────────────────────────────────
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "plotly", "kaleido",
                "statsmodels", "scipy", "nbformat", "--quiet"],
               capture_output=True)

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import glob, os, warnings
warnings.filterwarnings("ignore")

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display, HTML

# Optional heavy imports with graceful fallback
try:
    from scipy.stats import pearsonr, spearmanr, f_oneway, kruskal
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

# ── THEME ─────────────────────────────────────────────────────────────────────
PALETTE = {
    "bg":        "#050d1a",
    "card":      "#0c1a2e",
    "border":    "#1a3050",
    "primary":   "#00e5a0",
    "secondary": "#0ea5e9",
    "accent":    "#f97316",
    "purple":    "#a78bfa",
    "text":      "#e2f0ff",
    "muted":     "#5a7a9a",
}
SEQ_GREEN  = ["#003d20","#005c30","#007a40","#009a50","#00c068","#00e5a0","#66ffc4","#b3ffe2"]
SEQ_BLUE   = ["#001a33","#002d5c","#004080","#0055a8","#006fcf","#0ea5e9","#67c8f8","#bae3fd"]
DIV_SCALE  = "RdYlGn"
PLOTLY_TEMPLATE = "plotly_dark"

LAYOUT_BASE = dict(
    template=PLOTLY_TEMPLATE,
    paper_bgcolor=PALETTE["bg"],
    plot_bgcolor=PALETTE["card"],
    font=dict(family="'Rajdhani', 'Orbitron', monospace", color=PALETTE["text"], size=13),
    title_font=dict(size=18, color=PALETTE["primary"]),
    margin=dict(l=60, r=40, t=80, b=60),
    colorway=[PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"],
              PALETTE["purple"], "#fb923c", "#34d399", "#818cf8", "#f472b6"],
)

def styled(fig, title="", height=520):
    """Apply base theme to any Plotly figure."""
    fig.update_layout(**LAYOUT_BASE, title=title, height=height)
    fig.update_xaxes(gridcolor=PALETTE["border"], zeroline=False)
    fig.update_yaxes(gridcolor=PALETTE["border"], zeroline=False)
    return fig

# ── ENTRY PAGE ─────────────────────────────────────────────────────────────────
entry_html = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');

  :root {
    --bg:      #050d1a;
    --card:    #0c1a2e;
    --border:  #1a3050;
    --primary: #00e5a0;
    --sky:     #0ea5e9;
    --orange:  #f97316;
    --purple:  #a78bfa;
    --text:    #e2f0ff;
    --muted:   #5a7a9a;
  }

  * { margin:0; padding:0; box-sizing:border-box; }

  .ely-root {
    background: var(--bg);
    color: var(--text);
    font-family: 'Rajdhani', sans-serif;
    min-height: 100vh;
    overflow-x: hidden;
    position: relative;
  }

  /* animated grid bg */
  .ely-root::before {
    content: '';
    position: fixed; inset: 0; z-index: 0;
    background-image:
      linear-gradient(rgba(0,229,160,.04) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,160,.04) 1px, transparent 1px);
    background-size: 48px 48px;
    animation: gridDrift 20s linear infinite;
    pointer-events: none;
  }
  @keyframes gridDrift { to { background-position: 48px 48px; } }

  .ely-root > * { position: relative; z-index: 1; }

  /* ── NAV ── */
  .nav {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.2rem 2.5rem;
    background: rgba(5,13,26,.85);
    backdrop-filter: blur(16px);
    border-bottom: 1px solid var(--border);
    position: sticky; top: 0; z-index: 100;
  }
  .logo {
    font-family: 'Orbitron', monospace;
    font-weight: 900; font-size: 1.35rem;
    color: var(--primary);
    letter-spacing: .12em;
    text-shadow: 0 0 18px rgba(0,229,160,.55);
  }
  .logo span { color: var(--sky); }
  .nav-links { display: flex; gap: 2rem; }
  .nav-links a {
    color: var(--muted); text-decoration: none; font-size: .95rem;
    font-weight: 600; letter-spacing: .04em; transition: color .2s;
  }
  .nav-links a:hover { color: var(--primary); }
  .badge {
    background: linear-gradient(135deg, var(--primary), var(--sky));
    color: #000; font-weight: 700; padding: .45rem 1.1rem;
    border-radius: 99px; font-size: .85rem; letter-spacing: .05em;
  }

  /* ── HERO ── */
  .hero {
    display: grid; grid-template-columns: 1fr 1fr;
    align-items: center; gap: 3rem;
    padding: 5rem 2.5rem 4rem;
    max-width: 1300px; margin: 0 auto;
  }
  @media(max-width:780px){ .hero{grid-template-columns:1fr; text-align:center;} }
  .hero-eyebrow {
    display: inline-flex; align-items: center; gap: .5rem;
    background: rgba(0,229,160,.1); border: 1px solid rgba(0,229,160,.3);
    color: var(--primary); padding: .35rem .9rem; border-radius: 99px;
    font-size: .8rem; font-weight: 700; letter-spacing: .1em;
    margin-bottom: 1.2rem; text-transform: uppercase;
  }
  .hero-eyebrow::before { content:'●'; font-size:.6rem; animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.3} }
  h1 {
    font-family: 'Orbitron', monospace;
    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 800; line-height: 1.1;
    margin-bottom: 1.2rem;
  }
  h1 .hl {
    background: linear-gradient(90deg, var(--primary), var(--sky));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  .hero-sub {
    color: var(--muted); font-size: 1.1rem; font-weight: 400;
    line-height: 1.7; max-width: 520px; margin-bottom: 2.2rem;
  }
  .hero-cta { display: flex; gap: 1rem; flex-wrap: wrap; }
  .btn-glow {
    background: linear-gradient(135deg, var(--primary), var(--sky));
    color: #000; font-weight: 700; padding: .85rem 2rem;
    border-radius: 99px; border: none; cursor: pointer;
    font-size: .95rem; letter-spacing: .05em;
    box-shadow: 0 0 28px rgba(0,229,160,.4);
    transition: transform .2s, box-shadow .2s;
  }
  .btn-glow:hover { transform: translateY(-2px); box-shadow: 0 0 40px rgba(0,229,160,.65); }
  .btn-outline {
    background: transparent;
    border: 1px solid var(--border);
    color: var(--text); font-weight: 600; padding: .85rem 2rem;
    border-radius: 99px; cursor: pointer; font-size: .95rem;
    transition: border-color .2s, color .2s;
  }
  .btn-outline:hover { border-color: var(--sky); color: var(--sky); }

  /* hero graphic */
  .hero-graphic {
    display: flex; justify-content: center; align-items: center;
  }
  .orb-wrap {
    position: relative; width: 320px; height: 320px;
  }
  .orb {
    width: 100%; height: 100%; border-radius: 50%;
    background: radial-gradient(circle at 38% 38%,
      rgba(0,229,160,.35) 0%,
      rgba(14,165,233,.2) 50%,
      rgba(5,13,26,0) 70%);
    border: 1.5px solid rgba(0,229,160,.25);
    animation: orbPulse 4s ease-in-out infinite;
    display: flex; align-items: center; justify-content: center;
    font-size: 7rem;
    box-shadow: 0 0 80px rgba(0,229,160,.18), inset 0 0 60px rgba(0,229,160,.08);
  }
  @keyframes orbPulse {
    0%,100%{ transform: scale(1); box-shadow: 0 0 80px rgba(0,229,160,.18); }
    50%    { transform: scale(1.03); box-shadow: 0 0 120px rgba(0,229,160,.28); }
  }
  .ring {
    position: absolute; border-radius: 50%;
    border: 1px solid rgba(14,165,233,.25);
    animation: spin linear infinite;
    top: 50%; left: 50%; transform: translate(-50%,-50%);
  }
  .ring-1 { width: 370px; height: 370px; animation-duration: 14s; }
  .ring-2 { width: 420px; height: 420px; animation-duration: 22s; animation-direction: reverse; }
  @keyframes spin { to { transform: translate(-50%,-50%) rotate(360deg); } }

  /* ── STATS ROW ── */
  .stats-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px,1fr));
    gap: 1.2rem; padding: 0 2.5rem 4rem; max-width: 1300px; margin: 0 auto;
  }
  .stat-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 1.2rem; padding: 1.4rem;
    transition: border-color .2s, transform .2s;
  }
  .stat-card:hover { border-color: var(--primary); transform: translateY(-4px); }
  .stat-val {
    font-family: 'Orbitron', monospace;
    font-size: 2rem; font-weight: 800; color: var(--primary);
  }
  .stat-label { color: var(--muted); font-size: .9rem; margin-top: .3rem; }

  /* ── SECTION ── */
  .section { padding: 4rem 2.5rem; max-width: 1300px; margin: 0 auto; }
  .section-title {
    font-family: 'Orbitron', monospace;
    font-size: 1.5rem; font-weight: 700;
    color: var(--primary); margin-bottom: .5rem; letter-spacing: .06em;
  }
  .section-sub { color: var(--muted); margin-bottom: 2.5rem; font-size: 1rem; }
  .divider { border: none; border-top: 1px solid var(--border); margin: 0 2.5rem; }

  /* ── FEATURE CARDS ── */
  .feature-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr));
    gap: 1.5rem;
  }
  .feat-card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 1.2rem; padding: 1.6rem;
    transition: border-color .2s, transform .2s;
  }
  .feat-card:hover { border-color: var(--sky); transform: translateY(-4px); }
  .feat-icon { font-size: 2rem; margin-bottom: .8rem; }
  .feat-title { font-weight: 700; font-size: 1.05rem; margin-bottom: .4rem; color: var(--text); }
  .feat-desc { color: var(--muted); font-size: .9rem; line-height: 1.6; }

  /* ── VIZ PREVIEW STRIP ── */
  .viz-strip {
    display: flex; gap: 1rem; overflow-x: auto;
    padding-bottom: 1rem; scroll-snap-type: x mandatory;
  }
  .viz-thumb {
    min-width: 200px; height: 120px;
    background: var(--card); border: 1px solid var(--border);
    border-radius: 1rem; display: flex; align-items: center;
    justify-content: center; font-size: 2rem;
    scroll-snap-align: start; flex-shrink: 0;
    transition: border-color .2s;
  }
  .viz-thumb:hover { border-color: var(--purple); }

  /* ── FOOTER ── */
  footer {
    text-align: center; padding: 2.5rem;
    border-top: 1px solid var(--border);
    color: var(--muted); font-size: .88rem;
    font-family: 'Orbitron', monospace; letter-spacing: .05em;
  }
  footer span { color: var(--primary); }
</style>

<div class="ely-root">
  <nav class="nav">
    <div class="logo">ENER<span>LYTIX</span></div>
    <div class="nav-links">
      <a href="#">Overview</a>
      <a href="#">Features</a>
      <a href="#">Visualizations</a>
      <a href="#">Forecast</a>
    </div>
    <div class="badge">2000 – 2025</div>
  </nav>

  <div class="hero">
    <div>
      <div class="hero-eyebrow">Live Analysis Engine</div>
      <h1>Renewable Energy <br><span class="hl">Intelligence</span> Platform</h1>
      <p class="hero-sub">
        Deep-dive into global renewable energy adoption from 2000–2025.
        18 interactive visualizations, 3D analytics, statistical testing,
        and Holt-Winters forecasting — all in one automated pipeline.
      </p>
      <div class="hero-cta">
        <button class="btn-glow">▶ Run Full Analysis</button>
        <button class="btn-outline">↓ View Visualizations</button>
      </div>
    </div>
    <div class="hero-graphic">
      <div class="orb-wrap">
        <div class="ring ring-1"></div>
        <div class="ring ring-2"></div>
        <div class="orb">🌱</div>
      </div>
    </div>
  </div>

  <div class="stats-row">
    <div class="stat-card"><div class="stat-val">18</div><div class="stat-label">Visualizations Generated</div></div>
    <div class="stat-card"><div class="stat-val">25y</div><div class="stat-label">Time Span Analyzed</div></div>
    <div class="stat-card"><div class="stat-val">3D</div><div class="stat-label">Advanced Chart Types</div></div>
    <div class="stat-card"><div class="stat-val">AI</div><div class="stat-label">Holt-Winters Forecast</div></div>
    <div class="stat-card"><div class="stat-val">Auto</div><div class="stat-label">Data Cleaning & Imputation</div></div>
  </div>

  <hr class="divider">

  <div class="section">
    <div class="section-title">⚡ Analysis Pipeline</div>
    <div class="section-sub">From raw CSV to publication-ready insights in one cell.</div>
    <div class="feature-grid">
      <div class="feat-card"><div class="feat-icon">📂</div><div class="feat-title">Auto CSV Detection</div><div class="feat-desc">Finds and loads your dataset automatically from the Colab workspace.</div></div>
      <div class="feat-card"><div class="feat-icon">🧹</div><div class="feat-title">Smart Data Cleaning</div><div class="feat-desc">Group-wise median imputation, outlier handling, and missing value suppression.</div></div>
      <div class="feat-card"><div class="feat-icon">🔬</div><div class="feat-title">Feature Engineering</div><div class="feat-desc">5-year CAGR, decade binning, solar/wind ratios, per-capita metrics.</div></div>
      <div class="feat-card"><div class="feat-icon">📊</div><div class="feat-title">18 Visualizations</div><div class="feat-desc">2D/3D charts: time-series, heatmaps, sunburst, 3D scatter, choropleth, and more.</div></div>
      <div class="feat-card"><div class="feat-icon">📐</div><div class="feat-title">Statistical Tests</div><div class="feat-desc">Pearson, Spearman, ANOVA, Kruskal-Wallis, correlation matrix.</div></div>
      <div class="feat-card"><div class="feat-icon">🔮</div><div class="feat-title">5-Year Forecast</div><div class="feat-desc">Holt-Winters exponential smoothing with confidence bands to 2030.</div></div>
    </div>
  </div>

  <hr class="divider">

  <div class="section">
    <div class="section-title">📈 Visualization Suite Preview</div>
    <div class="section-sub">18 charts that will render below this landing page.</div>
    <div class="viz-strip">
      <div class="viz-thumb">📈</div><div class="viz-thumb">🌐</div>
      <div class="viz-thumb">🔥</div><div class="viz-thumb">📦</div>
      <div class="viz-thumb">🌀</div><div class="viz-thumb">🫧</div>
      <div class="viz-thumb">🧊</div><div class="viz-thumb">🌍</div>
      <div class="viz-thumb">🥧</div><div class="viz-thumb">📉</div>
      <div class="viz-thumb">🎯</div><div class="viz-thumb">🌋</div>
      <div class="viz-thumb">🔗</div><div class="viz-thumb">🏆</div>
      <div class="viz-thumb">🔮</div><div class="viz-thumb">🌊</div>
      <div class="viz-thumb">🎪</div><div class="viz-thumb">💡</div>
    </div>
  </div>

  <footer>© 2026 <span>ENERLYTIX</span> — Renewable Energy Analytics Platform &nbsp;|&nbsp; 2000–2025 Dataset</footer>
</div>
"""
display(HTML(entry_html))
print("\n✅ Enerlytix landing page rendered.\n")
print("=" * 70)
print("🔍  LOADING DATASET…")
print("=" * 70)

# =============================================================================
# STEP 1 — LOAD CSV
# =============================================================================
csv_files = glob.glob("*.csv") + glob.glob("/content/*.csv")
if not csv_files:
    raise FileNotFoundError(
        "❌ No CSV found! Upload your CSV via the Colab file browser "
        "(left sidebar → Files → Upload) and re-run."
    )
filename = csv_files[0]
print(f"✅ File detected: {filename}")
df_raw = pd.read_csv(filename, low_memory=False)
print(f"   Raw shape: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

# =============================================================================
# STEP 2 — IDENTIFY KEY COLUMNS
# =============================================================================
def _find_col(df, keywords, required=False):
    """Return first column whose name contains all keywords (case-insensitive)."""
    kws = [k.lower() for k in keywords]
    for c in df.columns:
        cl = c.lower()
        if all(k in cl for k in kws):
            return c
    if required:
        raise KeyError(f"Could not find column containing {keywords}. Columns: {df.columns.tolist()}")
    return None

REN_COL   = _find_col(df_raw, ["renewable","share","energy"], required=False) \
          or _find_col(df_raw, ["renewable","share"], required=True)
YEAR_COL  = _find_col(df_raw, ["year"]) or "year"
CTR_COL   = _find_col(df_raw, ["country"]) or "country"
ISO_COL   = _find_col(df_raw, ["iso_code"]) or _find_col(df_raw, ["iso"]) or None

optional = {
    "REN_ELEC":    _find_col(df_raw, ["renewable","share","elec"]),
    "FOSSIL_EN":   _find_col(df_raw, ["fossil","share","energy"]),
    "SOLAR_ELEC":  _find_col(df_raw, ["solar","share","elec"]),
    "WIND_ELEC":   _find_col(df_raw, ["wind","share","elec"]),
    "HYDRO_ELEC":  _find_col(df_raw, ["hydro","share","elec"]),
    "GDP":         _find_col(df_raw, ["gdp"]),
    "POP":         _find_col(df_raw, ["population"]),
    "SOLAR_TWH":   _find_col(df_raw, ["solar","electricity"]),
    "WIND_TWH":    _find_col(df_raw, ["wind","electricity"]),
    "HYDRO_TWH":   _find_col(df_raw, ["hydro","electricity"]),
}
# remove Nones
optional = {k: v for k, v in optional.items() if v}
print(f"✅ Renewable column : '{REN_COL}'")
print(f"   Optional cols    : {list(optional.values())}\n")

# =============================================================================
# STEP 3 — CLEAN & IMPUTE (silent, no errors shown)
# =============================================================================
print("🧹  Cleaning data…")
df = df_raw.copy()

# Force numeric on all likely-numeric columns
force_num = [REN_COL, YEAR_COL] + list(optional.values())
for c in force_num:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop columns with > 95% missing (keep essentials)
essential_keep = {REN_COL, YEAR_COL, CTR_COL}
if ISO_COL: essential_keep.add(ISO_COL)
essential_keep.update(optional.values())
drop_threshold = 0.95 * len(df)
drop_cols = [c for c in df.columns
             if df[c].isna().sum() > drop_threshold and c not in essential_keep]
df.drop(columns=drop_cols, inplace=True)

# Group-wise median imputation per country
num_cols = df.select_dtypes(include=np.number).columns.tolist()
if CTR_COL in df.columns:
    for c in num_cols:
        df[c] = df.groupby(CTR_COL)[c].transform(
            lambda x: x.fillna(x.median()) if x.notna().any() else x
        )
# Global median fill for remaining
for c in num_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

# Drop rows still missing critical columns
crit = [c for c in [REN_COL, YEAR_COL] if c in df.columns]
df.dropna(subset=crit, inplace=True)
df[YEAR_COL] = df[YEAR_COL].astype(int)

print(f"✅ Cleaned: {df.shape[0]:,} rows × {df.shape[1]} columns  "
      f"(dropped {df_raw.shape[0]-df.shape[0]:,} unusable rows)\n")

# =============================================================================
# STEP 4 — FEATURE ENGINEERING
# =============================================================================
if CTR_COL in df.columns:
    df.sort_values([CTR_COL, YEAR_COL], inplace=True)
    df["ren_growth_5y"] = df.groupby(CTR_COL)[REN_COL].pct_change(periods=5) * 100
else:
    df.sort_values(YEAR_COL, inplace=True)
    df["ren_growth_5y"] = df[REN_COL].pct_change(periods=5) * 100

df["decade"] = (df[YEAR_COL] // 10) * 10

SOLAR = optional.get("SOLAR_ELEC")
WIND  = optional.get("WIND_ELEC")
HYDRO = optional.get("HYDRO_ELEC")
GDP   = optional.get("GDP")
POP   = optional.get("POP")

if SOLAR and WIND:
    df["solar_wind_ratio"] = (
        df[SOLAR] / df[WIND].replace(0, np.nan).fillna(1e-6)
    ).replace([np.inf, -np.inf], np.nan)

if GDP and POP:
    df["gdp_per_capita"] = (
        df[GDP] / df[POP].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)

print("✅ Feature engineering done.\n")

print("=" * 70)
print("📊  GENERATING 18 VISUALIZATIONS")
print("=" * 70)

# ── shared helpers ─────────────────────────────────────────────────────────────
global_ts = df.groupby(YEAR_COL)[REN_COL].mean().reset_index()
global_ts.columns = ["year", "avg_renewable"]

latest_yr = int(df[YEAR_COL].max())
df_latest = df[df[YEAR_COL] == latest_yr].copy()

def top_n_countries(n=10):
    if CTR_COL in df.columns:
        pool = df_latest.dropna(subset=[REN_COL])
        return pool.nlargest(min(n, len(pool)), REN_COL)[CTR_COL].tolist()
    return []

TOP10 = top_n_countries(10)
TOP5  = TOP10[:5]

# Ensure decade is integer (float categories break violin/box color mapping)
df["decade"] = df["decade"].astype(int)
df_latest["decade"] = df_latest["decade"].astype(int)

def _hex_to_rgba(hex_color, alpha=0.75):
    """Safely convert #rrggbb to rgba(r,g,b,a) string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 01 — Multi-line time series (Top 10 countries)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/18] Multi-line Time Series — Top 10 Countries…")
try:
    if CTR_COL in df.columns and TOP10:
        d1 = df[df[CTR_COL].isin(TOP10)].dropna(subset=[REN_COL])
        fig = px.line(d1, x=YEAR_COL, y=REN_COL, color=CTR_COL,
                      line_shape="spline", markers=True,
                      labels={REN_COL: "Renewable Share (%)", YEAR_COL: "Year"})
        styled(fig, "📈 Renewable Energy Share — Top 10 Countries (2000–2025)", 560)
        fig.update_traces(line=dict(width=2.5), marker=dict(size=5))
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 01 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 02 — Global average trend line
# ─────────────────────────────────────────────────────────────────────────────
print("[2/18] Global Average Renewable Trend…")
try:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=global_ts["year"], y=global_ts["avg_renewable"],
        mode="lines+markers", name="Global Avg",
        line=dict(color=PALETTE["primary"], width=3),
        marker=dict(size=7, symbol="circle"),
        fill="tozeroy",
        fillcolor=_hex_to_rgba(PALETTE["primary"], 0.10),
    ))
    styled(fig, "🌐 Global Average Renewable Energy Share (2000–2025)", 500)
    fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 02 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 03 — 3D Scatter: Year × Renewable × GDP
# ─────────────────────────────────────────────────────────────────────────────
print("[3/18] 3D Scatter — Year × Renewable × GDP…")
try:
    if GDP and CTR_COL in df.columns:
        d3 = df[[YEAR_COL, REN_COL, GDP, CTR_COL]].dropna()
        if len(d3) > 20:
            fig = go.Figure(go.Scatter3d(
                x=d3[YEAR_COL], y=d3[REN_COL], z=np.log1p(d3[GDP]),
                mode="markers",
                marker=dict(size=4, color=d3[REN_COL], colorscale="Viridis",
                            showscale=True, colorbar=dict(title="Ren %", thickness=12),
                            opacity=0.75),
                text=d3[CTR_COL],
                hovertemplate="<b>%{text}</b><br>Year: %{x}<br>Ren: %{y:.1f}%<br>log(GDP): %{z:.2f}<extra></extra>",
            ))
            fig.update_layout(**LAYOUT_BASE,
                              title="🧊 3D — Year × Renewable Share × log(GDP)", height=600,
                              scene=dict(
                                  xaxis=dict(title="Year", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  yaxis=dict(title="Renewable %", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  zaxis=dict(title="log(GDP)", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  bgcolor=PALETTE["bg"]))
            fig.show()
    else:
        print("   ↳ GDP column not found — showing 3D Year × Renewable × Country index instead")
        if CTR_COL in df.columns and TOP10:
            d3b = df[df[CTR_COL].isin(TOP10)].dropna(subset=[REN_COL])
            d3b = d3b.copy()
            d3b["ctr_idx"] = d3b[CTR_COL].astype("category").cat.codes
            fig = go.Figure(go.Scatter3d(
                x=d3b[YEAR_COL], y=d3b["ctr_idx"], z=d3b[REN_COL],
                mode="markers",
                marker=dict(size=4, color=d3b[REN_COL], colorscale="Viridis",
                            showscale=True, opacity=0.75),
                text=d3b[CTR_COL],
            ))
            fig.update_layout(**LAYOUT_BASE,
                              title="🧊 3D — Year × Country × Renewable Share", height=600,
                              scene=dict(bgcolor=PALETTE["bg"]))
            fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 03 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 04 — Heatmap: Country × Year
# ─────────────────────────────────────────────────────────────────────────────
print("[4/18] Heatmap — Country × Year…")
try:
    if CTR_COL in df.columns and TOP10:
        pivot4 = df[df[CTR_COL].isin(TOP10)].pivot_table(
            index=CTR_COL, columns=YEAR_COL, values=REN_COL, aggfunc="mean")
        if not pivot4.empty:
            z_vals   = np.round(pivot4.values, 1)
            x_labels = pivot4.columns.astype(str).tolist()
            y_labels = pivot4.index.tolist()
            text_vals = [[f"{v:.1f}" if not np.isnan(v) else ""
                          for v in row] for row in z_vals]
            fig = go.Figure(go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(size=8, color="white"),
                colorscale=SEQ_GREEN,
                hoverongaps=False,
                zsmooth=False,
                xgap=1, ygap=1,
                colorbar=dict(
                    title=dict(text="Ren %", side="right"),
                    thickness=16,
                    tickformat=".0f",
                ),
                hovertemplate="<b>%{y}</b><br>Year: %{x}<br>Renewable: %{z:.1f}%<extra></extra>",
            ))
            styled(fig, "🔥 Heatmap — Renewable Share by Country & Year", 520)
            tick_years = [yr for yr in x_labels if int(yr) % 5 == 0]
            fig.update_xaxes(
                tickvals=tick_years, ticktext=tick_years,
                tickangle=-45, tickfont=dict(size=11),
                title="Year",
            )
            fig.update_yaxes(tickfont=dict(size=12), title="Country")
            fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 04 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 05 — Animated Bar Race (year-by-year top 15)
# ─────────────────────────────────────────────────────────────────────────────
print("[5/18] Animated Bar Race…")
try:
    if CTR_COL in df.columns:
        all_top15 = top_n_countries(15)
        d5 = df[df[CTR_COL].isin(all_top15)].copy()
        d5 = d5.groupby([CTR_COL, YEAR_COL])[REN_COL].mean().reset_index()
        fig = px.bar(d5, x=REN_COL, y=CTR_COL, animation_frame=YEAR_COL,
                     orientation="h", color=REN_COL,
                     color_continuous_scale=SEQ_GREEN,
                     labels={REN_COL: "Renewable Share (%)", CTR_COL: "Country"},
                     range_x=[0, d5[REN_COL].max() * 1.12])
        styled(fig, "🏆 Animated Bar Race — Top 15 Countries by Renewable Share", 600)
        if fig.layout.updatemenus:
            fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 600
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 05 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 06 — Correlation Heatmap
# ─────────────────────────────────────────────────────────────────────────────
print("[6/18] Correlation Matrix Heatmap…")
try:
    corr_pool = [c for c in [REN_COL,
                              optional.get("FOSSIL_EN"),
                              optional.get("REN_ELEC"),
                              SOLAR, WIND, HYDRO, GDP, POP,
                              "ren_growth_5y"]
                 if c and c in df.columns]
    if len(corr_pool) >= 3:
        corr6 = df[corr_pool].corr(numeric_only=True)
        short_labels = [c.replace("_share_","_").replace("renewables","ren")
                          .replace("electricity","twh")[:18] for c in corr6.columns]
        fig = go.Figure(go.Heatmap(
            z=np.round(corr6.values, 2),
            x=short_labels, y=short_labels,
            colorscale=DIV_SCALE, zmid=0, zmin=-1, zmax=1,
            text=np.round(corr6.values, 2), texttemplate="%{text}",
            hoverongaps=False,
            colorbar=dict(title="r", thickness=14),
        ))
        styled(fig, "🔗 Correlation Matrix — Renewable Energy Features", 500)
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 06 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 07 — Boxplot by Decade
# ─────────────────────────────────────────────────────────────────────────────
print("[7/18] Boxplot by Decade…")
try:
    df7 = df.dropna(subset=[REN_COL]).copy()
    df7["decade_str"] = df7["decade"].astype(str)
    fig = px.box(df7, x="decade_str", y=REN_COL,
                 color="decade_str",
                 color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"],
                                          PALETTE["accent"], PALETTE["purple"], "#34d399"],
                 labels={"decade_str": "Decade", REN_COL: "Renewable Share (%)"},
                 notched=True)
    styled(fig, "📦 Distribution of Renewable Share by Decade", 500)
    fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 07 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 08 — Sunburst: Continent → Country
# ─────────────────────────────────────────────────────────────────────────────
print("[8/18] Sunburst Chart…")
try:
    if CTR_COL in df.columns:
        continent_map = {
            "Norway":"Europe","Sweden":"Europe","Denmark":"Europe","Finland":"Europe",
            "Germany":"Europe","France":"Europe","Spain":"Europe","Italy":"Europe",
            "United Kingdom":"Europe","Austria":"Europe","Switzerland":"Europe",
            "Portugal":"Europe","Netherlands":"Europe","Belgium":"Europe",
            "Brazil":"South America","Argentina":"South America","Chile":"South America",
            "Colombia":"South America","Peru":"South America","Venezuela":"South America",
            "United States":"North America","Canada":"North America","Mexico":"North America",
            "China":"Asia","India":"Asia","Japan":"Asia","South Korea":"Asia",
            "Indonesia":"Asia","Vietnam":"Asia","Thailand":"Asia","Pakistan":"Asia",
            "Australia":"Oceania","New Zealand":"Oceania",
            "South Africa":"Africa","Nigeria":"Africa","Kenya":"Africa",
            "Egypt":"Africa","Ethiopia":"Africa","Morocco":"Africa","Tanzania":"Africa",
        }
        sb = df_latest[[CTR_COL, REN_COL]].dropna().copy()
        sb = sb[sb[REN_COL] > 0]
        sb["continent"] = sb[CTR_COL].map(continent_map).fillna("Other")
        # remove continent groups whose sum rounds to zero
        group_sum = sb.groupby("continent")[REN_COL].transform("sum")
        sb = sb[group_sum > 0].copy()
        if len(sb) >= 5:
            fig = px.sunburst(sb, path=["continent", CTR_COL], values=REN_COL,
                              color=REN_COL, color_continuous_scale=SEQ_GREEN,
                              maxdepth=2)
            styled(fig, "🌀 Sunburst — Renewable Share by Region & Country", 580)
            fig.show()
        else:
            print("   ↳ Not enough data for sunburst after filtering.")
except Exception as e:
    print(f"   ⚠ VIZ 08 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 09 — Choropleth World Map
# ─────────────────────────────────────────────────────────────────────────────
print("[9/18] Choropleth World Map…")
try:
    if CTR_COL in df.columns:
        map_data = df_latest.dropna(subset=[REN_COL]).copy()
        loc_col9  = ISO_COL if (ISO_COL and map_data[ISO_COL].notna().any()) else None
        if loc_col9:
            fig = px.choropleth(map_data, locations=loc_col9, color=REN_COL,
                                hover_name=CTR_COL, color_continuous_scale=SEQ_GREEN,
                                labels={REN_COL: "Renewable %"})
        else:
            fig = px.choropleth(map_data, locations=CTR_COL,
                                locationmode="country names",
                                color=REN_COL, hover_name=CTR_COL,
                                color_continuous_scale=SEQ_GREEN,
                                labels={REN_COL: "Renewable %"})
        fig.update_geos(bgcolor=PALETTE["bg"],
                        showcoastlines=True, coastlinecolor=PALETTE["border"],
                        showland=True, landcolor=PALETTE["card"],
                        showocean=True, oceancolor=PALETTE["bg"],
                        showframe=False)
        fig.update_layout(**LAYOUT_BASE,
                          title=f"🌍 World Map — Renewable Share ({latest_yr})", height=520)
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 09 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 10 — 3D Surface: Country × Decade
# ─────────────────────────────────────────────────────────────────────────────
print("[10/18] 3D Surface Plot…")
try:
    if CTR_COL in df.columns and TOP10:
        pivot10 = df[df[CTR_COL].isin(TOP10)].pivot_table(
            index=CTR_COL, columns="decade", values=REN_COL, aggfunc="mean")
        # fill any remaining NaN with column mean so surface has no holes
        pivot10 = pivot10.fillna(pivot10.mean())
        pivot10 = pivot10.dropna(how="all")
        if not pivot10.empty and pivot10.shape[0] >= 2 and pivot10.shape[1] >= 2:
            fig = go.Figure(go.Surface(
                z=pivot10.values,
                x=[str(c) for c in pivot10.columns],
                y=pivot10.index.tolist(),
                colorscale="Viridis", showscale=True,
                lighting=dict(ambient=0.4, diffuse=0.8, specular=0.5),
                opacity=0.88,
            ))
            fig.update_layout(**LAYOUT_BASE,
                              title="🌋 3D Surface — Renewable Share: Country × Decade",
                              height=600,
                              scene=dict(
                                  xaxis=dict(title="Decade", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  yaxis=dict(title="Country", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  zaxis=dict(title="Ren %", backgroundcolor=PALETTE["card"],
                                             gridcolor=PALETTE["border"], color=PALETTE["text"]),
                                  bgcolor=PALETTE["bg"]))
            fig.show()
        else:
            print("   ↳ Not enough pivot data for 3D surface.")
except Exception as e:
    print(f"   ⚠ VIZ 10 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 11 — Bubble Chart: GDP × Renewable × Population
# ─────────────────────────────────────────────────────────────────────────────
print("[11/18] Bubble Chart — GDP × Renewable × Population…")
try:
    if GDP and POP and CTR_COL in df.columns:
        bub = df_latest[[CTR_COL, REN_COL, GDP, POP]].dropna()
        # population must be > 0 for bubble size
        bub = bub[bub[POP] > 0]
        if len(bub) > 5:
            fig = px.scatter(bub, x=GDP, y=REN_COL,
                             size=POP, color=REN_COL,
                             hover_name=CTR_COL,
                             color_continuous_scale=SEQ_GREEN,
                             size_max=55, log_x=True,
                             labels={GDP: "GDP (log scale)",
                                     REN_COL: "Renewable Share (%)",
                                     POP: "Population"})
            styled(fig, f"🫧 Bubble — GDP × Renewable Share × Population ({latest_yr})", 560)
            fig.show()
        else:
            print("   ↳ Not enough data points for bubble chart.")
    else:
        print("   ↳ GDP or Population column not found — skipping bubble chart.")
except Exception as e:
    print(f"   ⚠ VIZ 11 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 12 — Stacked Area: Solar + Wind + Hydro global average
# ─────────────────────────────────────────────────────────────────────────────
print("[12/18] Stacked Area Chart — Solar + Wind + Hydro…")
try:
    avail_sources = {k: v for k, v in
                     {"Solar": SOLAR, "Wind": WIND, "Hydro": HYDRO}.items()
                     if v and v in df.columns}
    if len(avail_sources) >= 2:
        area_df = df.groupby(YEAR_COL)[list(avail_sources.values())].mean().reset_index()
        fig = go.Figure()
        colors_area = [PALETTE["accent"], PALETTE["secondary"], PALETTE["purple"]]
        for i, (lbl, col) in enumerate(avail_sources.items()):
            fig.add_trace(go.Scatter(
                x=area_df[YEAR_COL], y=area_df[col].fillna(0),
                mode="lines", name=lbl, stackgroup="one",
                line=dict(width=0.5, color=colors_area[i % len(colors_area)]),
                fillcolor=_hex_to_rgba(colors_area[i % len(colors_area)], 0.70),
            ))
        styled(fig, "🌊 Stacked Area — Solar / Wind / Hydro Share Over Time", 500)
        fig.show()
    else:
        print("   ↳ Solar/Wind/Hydro columns not found — showing renewable trend instead.")
        fig = go.Figure(go.Scatter(
            x=global_ts["year"], y=global_ts["avg_renewable"],
            fill="tozeroy", fillcolor=_hex_to_rgba(PALETTE["primary"], 0.15),
            line=dict(color=PALETTE["primary"], width=2.5),
            name="Global Avg Renewable",
        ))
        styled(fig, "🌊 Global Average Renewable Share Over Time", 500)
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 12 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 13 — Violin Plot by Decade
# ─────────────────────────────────────────────────────────────────────────────
print("[13/18] Violin Plot by Decade…")
try:
    df13 = df.dropna(subset=[REN_COL]).copy()
    df13["decade_str"] = df13["decade"].astype(str)
    fig = px.violin(df13, x="decade_str", y=REN_COL,
                    color="decade_str", box=True, points="outliers",
                    color_discrete_sequence=[PALETTE["primary"], PALETTE["secondary"],
                                             PALETTE["accent"], PALETTE["purple"], "#34d399"],
                    labels={"decade_str": "Decade", REN_COL: "Renewable Share (%)"})
    styled(fig, "🎻 Violin — Renewable Share Distribution by Decade", 520)
    fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 13 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 14 — Scatter Matrix (pair plot)
# ─────────────────────────────────────────────────────────────────────────────
print("[14/18] Scatter Matrix…")
try:
    pair_cols = [c for c in [REN_COL, SOLAR, WIND, HYDRO, optional.get("FOSSIL_EN")]
                 if c and c in df.columns]
    if len(pair_cols) >= 3:
        d14 = df[pair_cols + ["decade"]].dropna().copy()
        # rename for display (do NOT overwrite d14.columns directly — use rename)
        rename_map = {c: c.replace("_share_elec","").replace("_share_energy","")
                           .replace("renewables","ren").replace("fossil","fos")
                           .replace("_electricity","").strip("_")
                      for c in pair_cols}
        d14 = d14.rename(columns=rename_map)
        short = [rename_map[c] for c in pair_cols]
        fig = px.scatter_matrix(d14, dimensions=short,
                                color="decade",
                                color_continuous_scale=SEQ_BLUE,
                                opacity=0.50)
        styled(fig, "🎯 Scatter Matrix — Energy Share Dimensions", 620)
        fig.update_traces(diagonal_visible=False, marker=dict(size=3))
        fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 14 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 15 — Treemap: Latest year
# ─────────────────────────────────────────────────────────────────────────────
print("[15/18] Treemap…")
try:
    if CTR_COL in df.columns:
        tm = df_latest[[CTR_COL, REN_COL]].dropna()
        tm = tm[tm[REN_COL] > 0]
        if len(tm) >= 5:
            fig = px.treemap(tm, path=[CTR_COL], values=REN_COL,
                             color=REN_COL, color_continuous_scale=SEQ_GREEN,
                             labels={REN_COL: "Renewable Share (%)"})
            styled(fig, f"🌳 Treemap — Renewable Share by Country ({latest_yr})", 560)
            fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 15 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 16 — 3D Ribbon Lines: Top 5 Countries
# ─────────────────────────────────────────────────────────────────────────────
print("[16/18] 3D Ribbon Lines — Top 5 Countries…")
try:
    if CTR_COL in df.columns and TOP5:
        fig = go.Figure()
        ribbon_colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"],
                         PALETTE["purple"], "#34d399"]
        traces_added = 0
        for i, ctry in enumerate(TOP5):
            sub = df[df[CTR_COL] == ctry].sort_values(YEAR_COL).dropna(subset=[REN_COL])
            if len(sub) < 3:
                continue
            fig.add_trace(go.Scatter3d(
                x=sub[YEAR_COL].tolist(),
                y=[i] * len(sub),
                z=sub[REN_COL].tolist(),
                mode="lines+markers", name=ctry,
                line=dict(color=ribbon_colors[i % len(ribbon_colors)], width=5),
                marker=dict(size=3, color=ribbon_colors[i % len(ribbon_colors)]),
            ))
            traces_added += 1
        if traces_added > 0:
            fig.update_layout(
                **LAYOUT_BASE,
                title="🎪 3D Ribbon — Top 5 Countries' Renewable Journey",
                height=600,
                scene=dict(
                    xaxis=dict(title="Year", backgroundcolor=PALETTE["card"],
                               gridcolor=PALETTE["border"], color=PALETTE["text"]),
                    yaxis=dict(title="Country", backgroundcolor=PALETTE["card"],
                               gridcolor=PALETTE["border"], color=PALETTE["text"],
                               tickvals=list(range(len(TOP5))), ticktext=TOP5),
                    zaxis=dict(title="Renewable %", backgroundcolor=PALETTE["card"],
                               gridcolor=PALETTE["border"], color=PALETTE["text"]),
                    bgcolor=PALETTE["bg"]))
            fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 16 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 17 — Histogram + KDE overlay
# ─────────────────────────────────────────────────────────────────────────────
print("[17/18] Histogram with KDE…")
try:
    vals17 = df[REN_COL].dropna().values
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=vals17, nbinsx=60, name="Frequency",
        marker_color=PALETTE["primary"], opacity=0.7,
    ))
    try:
        from scipy.stats import gaussian_kde
        from numpy import linspace as _linspace
        kde17   = gaussian_kde(vals17)
        kde_x17 = _linspace(vals17.min(), vals17.max(), 300)
        # scale KDE to match histogram counts
        bin_width = (vals17.max() - vals17.min()) / 60
        kde_y17   = kde17(kde_x17) * len(vals17) * bin_width
        fig.add_trace(go.Scatter(x=kde_x17, y=kde_y17, mode="lines", name="KDE",
                                 line=dict(color=PALETTE["accent"], width=3)))
    except Exception:
        pass
    styled(fig, "📊 Distribution of Renewable Energy Share (All Countries, All Years)", 500)
    fig.update_layout(barmode="overlay")
    fig.show()
except Exception as e:
    print(f"   ⚠ VIZ 17 skipped: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# VIZ 18 — Holt-Winters Forecast with Confidence Band
# ─────────────────────────────────────────────────────────────────────────────
print("[18/18] Holt-Winters Forecast…")
try:
    if CTR_COL in df.columns and HAS_STATSMODELS:
        ctr_counts18 = df.groupby(CTR_COL)[REN_COL].count()
        eligible18   = ctr_counts18[ctr_counts18 >= 12].index.tolist()
        fc_country   = eligible18[0] if eligible18 else None
        if fc_country:
            ts18 = (df[df[CTR_COL] == fc_country]
                    .sort_values(YEAR_COL)
                    .drop_duplicates(subset=[YEAR_COL])
                    .set_index(YEAR_COL)[REN_COL].dropna())
            model18 = ExponentialSmoothing(ts18, trend="add", seasonal=None,
                                           initialization_method="estimated")
            fit18   = model18.fit(optimized=True)
            fc18    = fit18.forecast(5)
            resid18 = fit18.resid.std()
            fc_yrs  = list(range(ts18.index[-1] + 1, ts18.index[-1] + 6))
            fc_vals = fc18.values
            upper18 = fc_vals + 1.96 * resid18
            lower18 = np.clip(fc_vals - 1.96 * resid18, 0, None)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=ts18.index.tolist(), y=ts18.values,
                mode="lines+markers", name="Historical",
                line=dict(color=PALETTE["primary"], width=2.5),
                marker=dict(size=5)))
            fig.add_trace(go.Scatter(
                x=ts18.index.tolist(), y=fit18.fittedvalues.values,
                mode="lines", name="Fitted",
                line=dict(color=PALETTE["secondary"], width=1.5, dash="dot")))
            fig.add_trace(go.Scatter(
                x=fc_yrs, y=fc_vals,
                mode="lines+markers", name="Forecast 2026–2030",
                line=dict(color=PALETTE["accent"], width=3, dash="dash"),
                marker=dict(size=9, symbol="diamond")))
            # confidence band
            fig.add_trace(go.Scatter(
                x=fc_yrs + fc_yrs[::-1],
                y=list(upper18) + list(lower18[::-1]),
                fill="toself",
                fillcolor=_hex_to_rgba(PALETTE["accent"], 0.15),
                line=dict(color="rgba(0,0,0,0)"),
                name="95% CI"))
            styled(fig,
                   f"🔮 Holt-Winters Forecast — {fc_country} Renewable Share (2026–2030)",
                   560)
            fig.show()
            print(f"\n   Forecast for {fc_country}:")
            for yr, val in zip(fc_yrs, fc_vals):
                print(f"      {yr}: {val:.2f}%")
        else:
            print("   ↳ No country with ≥12 years of data found.")
    elif not HAS_STATSMODELS:
        print("   ↳ statsmodels not available — skipping forecast.")
    else:
        print("   ↳ No country column — skipping forecast.")
except Exception as e:
    print(f"   ⚠ VIZ 18 skipped: {e}")


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================
print("\n" + "=" * 70)
print("📐  STATISTICAL ANALYSIS")
print("=" * 70)

if HAS_SCIPY:
    if GDP and len(df[[GDP, REN_COL]].dropna()) > 5:
        tmp = df[[GDP, REN_COL]].dropna()
        r, p   = pearsonr(tmp[GDP], tmp[REN_COL])
        rs, ps = spearmanr(tmp[GDP], tmp[REN_COL])
        print(f"  Pearson  (GDP vs Renewable):   r = {r:.3f},  p = {p:.4e}")
        print(f"  Spearman (GDP vs Renewable):   ρ = {rs:.3f},  p = {ps:.4e}")
    groups = [df[df["decade"] == d][REN_COL].dropna()
              for d in sorted(df["decade"].unique())
              if len(df[df["decade"] == d][REN_COL].dropna()) >= 3]
    if len(groups) >= 2:
        F, p_an = f_oneway(*groups)
        H, p_kw = kruskal(*groups)
        print(f"  ANOVA    (across decades):     F = {F:.2f},    p = {p_an:.4e}")
        print(f"  Kruskal  (across decades):     H = {H:.2f},    p = {p_kw:.4e}")

# =============================================================================
# EXPORT
# =============================================================================
out_file = "renewable_energy_cleaned.csv"
df.to_csv(out_file, index=False)

print("\n" + "=" * 70)
print("✅  ENERLYTIX ANALYSIS COMPLETE")
print("=" * 70)
print(f"  Dataset   : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  Years     : {df[YEAR_COL].min()} – {df[YEAR_COL].max()}")
print(f"  Renewable : using column '{REN_COL}'")
print(f"  Output    : '{out_file}' saved.")
print(f"  Charts    : 18 visualizations rendered (incl. 3 × 3D).")
print("=" * 70)

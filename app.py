from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from melbourne_model import predict_with_interval

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

# ---------------------------------------------------------------------------
# Page config & paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Melbourne Home Value",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
MODEL_PATH = ART / "model.joblib"
SUBURBS_PATH = ART / "suburbs.csv"
TYPE_STATS_PATH = ART / "suburb_type_stats.csv"
SALES_PATH = ART / "suburb_sales.csv"
PRED_PATH = ART / "test_predictions.csv"
IMPORTANCE_PATH = ART / "feature_importance.csv"
META_PATH = ART / "metadata.json"

TYPE_LABELS = {"h": "House", "t": "Townhouse", "u": "Unit / Apartment"}
TYPE_CHOICES = list(TYPE_LABELS.values())
TYPE_BY_LABEL = {v: k for k, v in TYPE_LABELS.items()}
METHOD_OPTIONS = {
    "Sold": "S",
    "Sold prior to auction": "SP",
    "Passed in": "PI",
    "Vendor bid": "VB",
    "Sold after auction": "SA",
}

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }

.stApp {
    background: #F4F6F8;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { padding-top: 1.3rem; padding-bottom: 3rem; max-width: 1450px; }
[data-testid="stSidebar"] { display: none; }

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 12px;
    padding: 42px 46px 38px;
    color: white;
    background: #172033;
    box-shadow: 0 12px 28px rgba(15,23,42,.12);
    margin-bottom: 18px;
}
.hero-kicker {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 0;
    background: transparent;
    border: none;
    font-size: 11.5px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
}
.hero h1 {
    margin: 18px 0 10px; font-size: clamp(34px, 4.3vw, 58px);
    line-height: 1.02; letter-spacing: -.045em; font-weight: 800; max-width: 780px;
}
.hero h1 span {
    color: #C8D5E8;
}
.hero p {
    margin: 0; max-width: 680px; color: rgba(255,255,255,.76);
    font-size: 16px; line-height: 1.65;
}
.hero-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 26px; }
.hero-chip {
    display: flex; align-items: center; gap: 8px;
    padding: 9px 14px; border-radius: 14px;
    background: rgba(255,255,255,.09);
    border: 1px solid rgba(255,255,255,.12);
    font-size: 12.5px; color: rgba(255,255,255,.88);
}
.hero-chip b { color: white; font-size: 14px; }
.hero-chip .dot { width: 7px; height: 7px; border-radius: 50%; background: #34D399; box-shadow: 0 0 0 4px rgba(52,211,153,.15); }

/* Stat strip */
.stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 4px 0 26px; }
.stat-card {
    background: rgba(255,255,255,.88); backdrop-filter: blur(10px);
    border: 1px solid rgba(15,23,42,.06); border-radius: 18px;
    padding: 15px 18px; box-shadow: 0 8px 24px rgba(15,23,42,.05);
}
.stat-card .label { color: #64748B; font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.stat-card .value { color: #0F172A; font-size: 24px; font-weight: 800; letter-spacing: -.02em; margin-top: 4px; }
.stat-card .sub { color: #94A3B8; font-size: 11.5px; margin-top: 1px; }

/* Section headings */
.section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; margin: 10px 0 14px; }
.section-left { display: flex; gap: 12px; align-items: center; }
.step-badge {
    width: 34px; height: 34px; border-radius: 8px; flex: 0 0 34px;
    background: #374151;
    color: white; display: grid; place-items: center;
    font-size: 12px; font-weight: 800; box-shadow: none;
}
.section-title { color: #0F172A; font-size: 20px; font-weight: 800; letter-spacing: -.025em; line-height: 1.1; }
.section-sub { color: #8190A5; font-size: 12.5px; margin-top: 3px; }
.section-note { color: #94A3B8; font-size: 12px; }

/* Panel / card */
.panel {
    background: rgba(255,255,255,.94);
    border: 1px solid rgba(15,23,42,.07);
    border-radius: 24px;
    padding: 20px;
    box-shadow: 0 12px 34px rgba(15,23,42,.06);
}
[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,.94);
    border: 1px solid rgba(15,23,42,.07) !important;
    border-radius: 24px;
    box-shadow: 0 12px 34px rgba(15,23,42,.06);
    padding: 10px 14px 6px;
}
.panel-tight { padding: 14px; }
.panel-title { color: #0F172A; font-weight: 800; font-size: 14px; letter-spacing: -.01em; }

/* Location card */
.location-card {
    display: flex; align-items: center; gap: 13px;
    border-radius: 18px; padding: 14px 16px; margin-top: 12px;
    background: linear-gradient(120deg, #F7F5FF 0%, #F0FAFF 100%);
    border: 1px solid rgba(109,93,246,.14);
}
.loc-icon {
    width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center;
    background: #374151; color: white; font-size: 11px; font-weight: 800;
    box-shadow: none; flex: 0 0 42px;
}
.loc-name { color: #111827; font-size: 18px; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; }
.loc-sub { color: #7C8AA0; font-size: 11.5px; margin-top: 2px; }
.loc-dist {
    margin-left: auto; text-align: right; color: #4F46E5; font-weight: 800; font-size: 14px;
    background: white; border: 1px solid rgba(109,93,246,.16); padding: 7px 11px; border-radius: 11px;
}
.loc-dist span { display: block; color: #94A3B8; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }

.loc-mini { display: grid; grid-template-columns: repeat(3,1fr); gap: 9px; margin-top: 10px; }
.loc-mini div { background: #F8FAFC; border: 1px solid #EEF2F7; border-radius: 12px; padding: 9px 11px; }
.loc-mini span { display: block; color: #94A3B8; font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.loc-mini b { color: #1E293B; font-size: 14px; }

/* Estimate card */
.estimate-card {
    position: relative; overflow: hidden; color: white; border-radius: 12px; padding: 26px;
    background: #172033;
    border: 1px solid #26334A;
    box-shadow: 0 10px 24px rgba(15,23,42,.12);
}
.estimate-top { display: flex; align-items: center; gap: 8px; color: rgba(255,255,255,.7); font-size: 11px; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }
.live-dot { width: 8px; height: 8px; border-radius: 50%; background: #34D399; box-shadow: 0 0 0 5px rgba(52,211,153,.14); }
.estimate-label { color: rgba(255,255,255,.65); font-size: 13px; margin-top: 22px; }
.estimate-price { font-size: clamp(40px, 5vw, 58px); font-weight: 800; letter-spacing: -.05em; line-height: 1; margin-top: 4px; }
.estimate-range { color: rgba(255,255,255,.72); font-size: 13px; margin-top: 10px; }
.estimate-range b { color: white; }
.estimate-divider { height: 1px; background: rgba(255,255,255,.13); margin: 20px 0 16px; }
.estimate-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.estimate-grid span { display: block; color: rgba(255,255,255,.45); font-size: 10px; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; }
.estimate-grid b { color: white; font-size: 13.5px; }
.estimate-note {
    margin-top: 18px; padding: 10px 12px; border-radius: 12px;
    background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.1);
    color: rgba(255,255,255,.72); font-size: 11.5px; line-height: 1.45;
}

/* Mini result stats */
.mini-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin-top: 12px; }
.mini-card { background: white; border: 1px solid rgba(15,23,42,.06); border-radius: 16px; padding: 13px 14px; box-shadow: 0 8px 20px rgba(15,23,42,.04); }
.mini-card span { display: block; color: #94A3B8; font-size: 10px; text-transform: uppercase; letter-spacing: .07em; font-weight: 700; }
.mini-card b { display: block; color: #0F172A; font-size: 18px; font-weight: 800; letter-spacing: -.02em; margin-top: 3px; }
.mini-card small { color: #94A3B8; font-size: 10.5px; }

.chip-up { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
.chip-down { background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
.chip-flat { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }

/* Empty state */
.empty-result {
    border-radius: 12px; padding: 32px;
    border: 1px dashed #CBD5E1;
    background: #FFFFFF;
    display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; min-height: 260px;
}
.empty-icon { width: 54px; height: 54px; border-radius: 10px; background: #EEF2F6; color: #475569; display: grid; place-items: center; font-size: 12px; font-weight: 800; margin-bottom: 10px; }
.empty-result b { color: #1E293B; font-size: 17px; }
.empty-result span { color: #94A3B8; font-size: 12.5px; max-width: 290px; margin-top: 5px; line-height: 1.5; }

/* Widgets */
[data-testid="stWidgetLabel"] p { color: #475569; font-size: 12px; font-weight: 700; }
[data-testid="stNumberInput"] input { color: #0F172A; font-weight: 700; }
div[data-baseweb="select"] > div { border-radius: 12px; border-color: #E2E8F0; }
[data-testid="stExpander"] { border: 1px solid #EEF2F7; border-radius: 14px; background: rgba(255,255,255,.6); }
[data-testid="stExpander"] summary p { font-size: 12.5px; font-weight: 700; color: #475569; }
.stRadio [role="radiogroup"] { gap: 6px; }
.stRadio [role="radiogroup"] label {
    background: #F8FAFC; border: 1px solid #EEF2F7; border-radius: 11px; padding: 7px 11px;
    transition: all .15s ease;
}
.stRadio [role="radiogroup"] label:hover { border-color: #C7D2FE; background: #F5F3FF; }

.stButton > button {
    border-radius: 14px; font-weight: 800; letter-spacing: -.01em; padding: .72rem 1rem;
    border: 1px solid transparent; transition: all .18s ease;
}
.stButton > button[kind="primary"] {
    background: #1F2937;
    color: white; box-shadow: none;
}
.stButton > button[kind="primary"]:hover { transform: none; background: #111827; box-shadow: none; }
.stButton > button[kind="secondary"] { background: white; color: #4F46E5; border-color: #E0E7FF; }

[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 5px; background: rgba(255,255,255,.7); padding: 5px; border-radius: 14px; border: 1px solid #EEF2F7; }
[data-testid="stTabs"] [data-baseweb="tab"] { border-radius: 10px; padding: 8px 15px; font-size: 12.5px; font-weight: 700; color: #64748B; }
[data-testid="stTabs"] [aria-selected="true"] { background: white; color: #4F46E5; box-shadow: 0 3px 10px rgba(15,23,42,.06); }

[data-testid="stAlert"] { border-radius: 14px; }

/* Footer */
.footer {
    margin-top: 34px; padding: 18px 4px 0; border-top: 1px solid #E8EDF5;
    color: #94A3B8; font-size: 11.5px; line-height: 1.65;
}
.footer b { color: #64748B; }

@media (max-width: 900px) {
    .stat-grid { grid-template-columns: repeat(2, 1fr); }
    .hero { padding: 30px 26px; border-radius: 22px; }
    .estimate-grid { grid-template-columns: 1fr 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


if not MODEL_PATH.exists():
    st.error(
        "**Model artifacts not found.** Run `python train_model.py` in the project "
        "folder once, then reload this page."
    )
    st.stop()

model = load_model(str(MODEL_PATH))
suburbs = load_csv(str(SUBURBS_PATH))
type_stats = load_csv(str(TYPE_STATS_PATH))
sales = load_csv(str(SALES_PATH))
preds = load_csv(str(PRED_PATH))
metadata = load_json(str(META_PATH))
importance = load_csv(str(IMPORTANCE_PATH)) if IMPORTANCE_PATH.exists() else None
sales["Date"] = pd.to_datetime(sales["Date"], dayfirst=True, errors="coerce")

suburb_names = suburbs["Suburb"].tolist()
suburb_lookup = suburbs.set_index("Suburb")
type_stats_lookup = type_stats.set_index(["Suburb", "Type"])
CBD = metadata.get("cbd", {"lat": -37.8136, "lon": 144.9631})
TEST_METRICS = metadata["test_metrics"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def money(value: float) -> str:
    return f"${value:,.0f}"


def short_money(value: float) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"${value / 1_000:.0f}k"
    return f"${value:,.0f}"


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def nearest_suburb(lat: float, lon: float) -> str:
    lat_km = (suburbs["Lattitude"].to_numpy() - lat) * 111.0
    lon_km = (suburbs["Longtitude"].to_numpy() - lon) * 88.0
    dist = np.sqrt(lat_km**2 + lon_km**2)
    return str(suburbs.iloc[int(np.argmin(dist))]["Suburb"])


def price_color(price: float) -> str:
    if price < 600_000:
        return "#22D3EE"
    if price < 850_000:
        return "#34D399"
    if price < 1_200_000:
        return "#FBBF24"
    if price < 1_700_000:
        return "#FB7185"
    return "#8B5CF6"


def base_fig(height: int = 330):
    fig = go.Figure()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#475569", size=12),
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#E2E8F0",
            font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#E2E8F0")
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7", zeroline=False, linecolor="#E2E8F0")
    return fig


def typical_defaults(property_type: str) -> dict:
    if property_type == "u":
        return {"rooms": 2, "bathrooms": 1, "cars": 1, "landsize": 0, "building": 70, "year_built": 2005}
    if property_type == "t":
        return {"rooms": 3, "bathrooms": 2, "cars": 1, "landsize": 180, "building": 130, "year_built": 2005}
    return {"rooms": 3, "bathrooms": 2, "cars": 1, "landsize": 550, "building": 160, "year_built": 2000}


def type_median(suburb: str, property_type: str, column: str, fallback: float) -> float:
    try:
        value = type_stats_lookup.loc[(suburb, property_type), column]
        if pd.notna(value):
            return float(value)
    except KeyError:
        pass
    return float(fallback)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "selected_suburb" not in st.session_state:
    default_suburb = "Richmond" if "Richmond" in suburb_names else suburb_names[0]
    row = suburb_lookup.loc[default_suburb]
    st.session_state.selected_suburb = default_suburb
    st.session_state.lat = float(row["Lattitude"])
    st.session_state.lon = float(row["Longtitude"])
    st.session_state.result = None
    st.session_state.map_center = [CBD["lat"], CBD["lon"]]
    st.session_state.map_zoom = 11

for key, value in typical_defaults("h").items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("type_label", "House")
st.session_state.setdefault("unknown_details", False)
st.session_state.setdefault("method_label", "Sold")
st.session_state.setdefault("valuation_date", date(2017, 6, 30))

# If a map click changed the suburb, sync the selectbox before it is created.
if st.session_state.pop("_sync_from_map", False):
    st.session_state["suburb_choice"] = st.session_state.selected_suburb


def _on_suburb_change():
    name = st.session_state["suburb_choice"]
    st.session_state.selected_suburb = name
    row = suburb_lookup.loc[name]
    st.session_state.lat = float(row["Lattitude"])
    st.session_state.lon = float(row["Longtitude"])
    st.session_state.result = None


def _on_type_change():
    defaults = typical_defaults(TYPE_BY_LABEL[st.session_state["type_label"]])
    for key, value in defaults.items():
        st.session_state[key] = value
    st.session_state.result = None


def _fill_typical():
    """Button callback: runs before widgets are re-created, so keys can be set safely."""
    type_code = TYPE_BY_LABEL[st.session_state["type_label"]]
    suburb = st.session_state.selected_suburb
    defaults = typical_defaults(type_code)
    st.session_state["rooms"] = int(
        round(type_median(suburb, type_code, "median_rooms", defaults["rooms"]))
    )
    st.session_state["bathrooms"] = int(
        round(type_median(suburb, type_code, "median_bathroom", defaults["bathrooms"]))
    )
    st.session_state["cars"] = int(
        round(type_median(suburb, type_code, "median_car", defaults["cars"]))
    )
    st.session_state["landsize"] = int(
        round(type_median(suburb, type_code, "median_landsize", defaults["landsize"]))
    )
    st.session_state["building"] = int(
        round(type_median(suburb, type_code, "median_building", defaults["building"]))
    )
    st.session_state["year_built"] = int(
        round(type_median(suburb, type_code, "median_year", defaults["year_built"]))
    )
    st.session_state.result = None


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
hero_type_code = TYPE_BY_LABEL[st.session_state.get("type_label", "House")]
hero_type_label = TYPE_LABELS[hero_type_code]
hero_median = type_median(
    st.session_state.selected_suburb,
    hero_type_code,
    "median_price",
    float(suburb_lookup.loc[st.session_state.selected_suburb, "median_price"]),
)

st.markdown(
    f"""
<div class="hero">
    <div class="hero-kicker"><span class="dot" style="width:7px;height:7px;border-radius:50%;background:#94A3B8;"></span> Melbourne property valuation</div>
    <h1>Find the value of your <span>next home</span>.</h1>
    <p>Pin a location on the map, describe the property, and get an instant market estimate
    powered by {metadata['n_rows']:,} real Melbourne sales and a Random Forest trained on 60+ signals.</p>
    <div class="hero-chips">
        <div class="hero-chip"><b>{metadata['n_rows']:,}</b> sales analysed</div>
        <div class="hero-chip"><b>{metadata['n_suburbs']}</b> suburbs covered</div>
        <div class="hero-chip"><b>{TEST_METRICS['R2']:.2f}</b> R² on hold-out data</div>
        <div class="hero-chip"><b>±{TEST_METRICS['MAPE']:.0f}%</b> typical error</div>
    </div>
</div>
<div class="stat-grid">
    <div class="stat-card"><div class="label">Market period</div><div class="value">2016 – 17</div><div class="sub">Melbourne auction data</div></div>
    <div class="stat-card"><div class="label">Median sale</div><div class="value">{short_money(float(sales['Price'].median()))}</div><div class="sub">Across all property types</div></div>
    <div class="stat-card"><div class="label">Suburb median</div><div class="value">{short_money(hero_median)}</div><div class="sub">{st.session_state.selected_suburb} · {hero_type_label}</div></div>
    <div class="stat-card"><div class="label">Model</div><div class="value">Random Forest</div><div class="sub">{metadata['n_train']:,} training sales · 200 trees</div></div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Map + controls
# ---------------------------------------------------------------------------
map_col, form_col = st.columns([1.06, 0.94], gap="large")

with map_col:
    st.markdown(
        """
<div class="section-head">
    <div class="section-left">
        <div class="step-badge">01</div>
        <div><div class="section-title">Pin your location</div><div class="section-sub">Click anywhere on the map — we snap to the nearest suburb</div></div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    choice = st.selectbox(
        "Or choose a suburb directly",
        suburb_names,
        index=suburb_names.index(st.session_state.selected_suburb),
        key="suburb_choice",
        on_change=_on_suburb_change,
    )

    map_type_code = TYPE_BY_LABEL[st.session_state.get("type_label", "House")]
    map_type_label = TYPE_LABELS[map_type_code]

    map_ready = False
    try:
        import folium
        from streamlit_folium import st_folium

        map_ready = True
    except Exception:
        map_ready = False

    if map_ready:
        center = st.session_state.get("map_center", [CBD["lat"], CBD["lon"]])
        zoom = st.session_state.get("map_zoom", 11)

        fmap = folium.Map(
            location=center,
            zoom_start=zoom,
            tiles=None,
            control_scale=True,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=(
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
            ),
            attr="Tiles © Esri — Esri, DeLorme, NAVTEQ",
            name="Light gray canvas",
            max_zoom=19,
        ).add_to(fmap)
        folium.TileLayer(
            tiles=(
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                "Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
            ),
            attr="Tiles © Esri",
            name="Labels",
            max_zoom=19,
        ).add_to(fmap)

        for _, r in suburbs.iterrows():
            selected = r["Suburb"] == st.session_state.selected_suburb
            t_price = type_median(
                r["Suburb"], map_type_code, "median_price", float(r["median_price"])
            )
            t_sales = type_median(
                r["Suburb"], map_type_code, "sales", float(r["sales"])
            )
            radius = 4.2 + min(5.0, np.log1p(max(t_sales, 0.0)) * 0.95)
            folium.CircleMarker(
                location=[r["Lattitude"], r["Longtitude"]],
                radius=11 if selected else radius,
                color="#111827" if selected else price_color(t_price),
                weight=3.5 if selected else 1,
                fill=True,
                fill_color="#6D5DF6" if selected else price_color(t_price),
                fill_opacity=0.96 if selected else 0.68,
                tooltip=folium.Tooltip(
                    f"<b>{r['Suburb']}</b><br>Median {map_type_label.lower()} {money(t_price)}<br>"
                    f"{int(t_sales)} sales · {float(r['median_distance']):.1f} km to CBD",
                    sticky=True,
                ),
            ).add_to(fmap)

        folium.CircleMarker(
            location=[st.session_state.lat, st.session_state.lon],
            radius=16,
            color="#6D5DF6",
            weight=0,
            fill=True,
            fill_color="#6D5DF6",
            fill_opacity=0.16,
            tooltip="Your pinned location",
        ).add_to(fmap)

        legend = f"""
        <div style="position: fixed; bottom: 18px; left: 18px; z-index: 9999;
                    background: rgba(255,255,255,.96); border: 1px solid #E8EDF5; border-radius: 13px;
                    padding: 11px 13px; box-shadow: 0 8px 24px rgba(15,23,42,.12);
                    font: 11.5px 'Segoe UI', sans-serif; color: #475569; line-height: 1.9;">
            <div style="font-weight:800;color:#0F172A;margin-bottom:3px;">Median {map_type_label.lower()} price</div>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#22D3EE;margin-right:6px;"></span>&lt; $600k<br>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#34D399;margin-right:6px;"></span>$600k – $850k<br>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#FBBF24;margin-right:6px;"></span>$850k – $1.2M<br>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#FB7185;margin-right:6px;"></span>$1.2M – $1.7M<br>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#8B5CF6;margin-right:6px;"></span>&gt; $1.7M
        </div>
        """
        fmap.get_root().html.add_child(folium.Element(legend))

        map_out = st_folium(
            fmap,
            height=545,
            use_container_width=True,
            key="melbourne_map",
            returned_objects=["last_clicked", "center", "zoom"],
        )

        if map_out:
            if map_out.get("center"):
                c = map_out["center"]
                st.session_state.map_center = [c["lat"], c["lng"]]
            if map_out.get("zoom"):
                st.session_state.map_zoom = map_out["zoom"]

            clicked = map_out.get("last_clicked")
            if clicked:
                click_key = (round(clicked["lat"], 6), round(clicked["lng"], 6))
                if click_key != st.session_state.get("_last_click"):
                    st.session_state["_last_click"] = click_key
                    st.session_state.selected_suburb = nearest_suburb(
                        clicked["lat"], clicked["lng"]
                    )
                    st.session_state.lat = float(clicked["lat"])
                    st.session_state.lon = float(clicked["lng"])
                    st.session_state.result = None
                    st.session_state["_sync_from_map"] = True
                    st.rerun()
    else:
        st.info(
            "Interactive map unavailable. Install `folium` and `streamlit-folium` "
            "(`pip install -r requirements.txt`) or use the suburb selector above."
        )
        st.map(
            suburbs[["Lattitude", "Longtitude"]].rename(
                columns={"Lattitude": "lat", "Longtitude": "lon"}
            ),
            use_container_width=True,
        )

    sel = suburb_lookup.loc[st.session_state.selected_suburb]
    sel_median = float(sel["median_price"])
    distance = haversine_km(
        st.session_state.lat, st.session_state.lon, CBD["lat"], CBD["lon"]
    )

    st.markdown(
        f"""
<div class="location-card">
    <div class="loc-icon">LOC</div>
    <div>
        <div class="loc-name">{st.session_state.selected_suburb}</div>
        <div class="loc-sub">{sel['region']} · {sel['council']}</div>
    </div>
    <div class="loc-dist">{distance:.1f} km<span>to CBD</span></div>
</div>
<div class="loc-mini">
    <div><span>Type median</span><b>{short_money(type_median(st.session_state.selected_suburb, map_type_code, 'median_price', sel_median))}</b></div>
    <div><span>Sales in data</span><b>{int(sel['sales'])}</b></div>
    <div><span>Properties</span><b>{int(sel['propertycount']):,}</b></div>
</div>
""",
        unsafe_allow_html=True,
    )

with form_col:
    st.markdown(
        """
<div class="section-head">
    <div class="section-left">
        <div class="step-badge">02</div>
        <div><div class="section-title">Describe the property</div><div class="section-sub">A few details sharpen the estimate</div></div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.radio(
        "Property type",
        TYPE_CHOICES,
        key="type_label",
        horizontal=True,
        on_change=_on_type_change,
    )

    type_code = TYPE_BY_LABEL[st.session_state["type_label"]]

    c1, c2, c3 = st.columns(3)
    with c1:
        rooms = st.number_input("Bedrooms", min_value=1, max_value=8, step=1, key="rooms")
    with c2:
        bathrooms = st.number_input(
            "Bathrooms", min_value=1, max_value=6, step=1, key="bathrooms"
        )
    with c3:
        cars = st.number_input("Car spaces", min_value=0, max_value=6, step=1, key="cars")

    c4, c5, c6 = st.columns(3)
    with c4:
        landsize = st.number_input(
            "Land size (m²)",
            min_value=0,
            max_value=20000,
            step=25,
            key="landsize",
            help="Use 0 for apartments.",
        )
    with c5:
        building = st.number_input(
            "Building area (m²)",
            min_value=0,
            max_value=2000,
            step=10,
            key="building",
        )
    with c6:
        year_built = st.number_input(
            "Year built",
            min_value=1800,
            max_value=2025,
            step=1,
            key="year_built",
        )

    unknown_details = st.checkbox(
        "I don't know the land size, building area or year built — use typical values",
        key="unknown_details",
    )

    st.button(
        "Fill with typical values for this suburb",
        use_container_width=True,
        type="secondary",
        on_click=_fill_typical,
    )

    with st.expander("Advanced settings", expanded=False):
        method_label = st.selectbox(
            "Sale method",
            list(METHOD_OPTIONS.keys()),
            key="method_label",
            help="How the property is sold. Most auctions are recorded as 'Sold'.",
        )
        valuation_date = st.date_input(
            "Market snapshot",
            min_value=date(2016, 1, 28),
            max_value=date(2018, 3, 17),
            key="valuation_date",
            help=(
                "The model learned the 2016–2017 Melbourne market. The snapshot controls "
                "the market-timing features; keep it inside the training period."
            ),
        )
        st.caption(
            "Region, council area, distance to the CBD and agency are filled automatically "
            "from the pinned location."
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    predict_clicked = st.button(
        "Estimate my property  →",
        type="primary",
        use_container_width=True,
    )

    # Keep the map/forms and result in sync
    method = METHOD_OPTIONS[st.session_state["method_label"]]
    if unknown_details:
        land_value = np.nan
        building_value = np.nan
        year_value = np.nan
    else:
        land_value = 0.0 if landsize == 0 else float(landsize)
        building_value = np.nan if building == 0 else float(building)
        year_value = np.nan if year_built < 1800 else float(year_built)

    if predict_clicked:
        distance = haversine_km(
            st.session_state.lat, st.session_state.lon, CBD["lat"], CBD["lon"]
        )
        input_row = pd.DataFrame(
            [
                {
                    "Rooms": float(rooms),
                    "Distance": round(distance, 2),
                    "Bathroom": float(bathrooms),
                    "Car": float(cars),
                    "YearBuilt": year_value,
                    "Lattitude": float(st.session_state.lat),
                    "Longtitude": float(st.session_state.lon),
                    "Propertycount": float(sel["propertycount"]),
                    "Landsize": land_value,
                    "BuildingArea": building_value,
                    "Type": type_code,
                    "Method": method,
                    "Regionname": sel["region"],
                    "CouncilArea": sel["council"],
                    "Suburb": st.session_state.selected_suburb,
                    "SellerG": sel["top_seller"],
                    "Date": pd.Timestamp(valuation_date).strftime("%d/%m/%Y"),
                }
            ]
        )
        with st.spinner("Reading the Melbourne market…"):
            price, _tree_low, _tree_high = predict_with_interval(model, input_row)

        # Calibrated 10–90 % band from hold-out relative errors (more honest than tree spread).
        q_low = float(TEST_METRICS.get("interval_low", -0.20))
        q_high = float(TEST_METRICS.get("interval_high", 0.25))
        low = float(price * (1 + q_low))
        high = float(price * (1 + q_high))

        signature = (
            st.session_state.selected_suburb,
            type_code,
            float(rooms),
            float(bathrooms),
            float(cars),
            None if unknown_details else float(landsize),
            None if unknown_details else float(building),
            None if unknown_details else float(year_built),
            method,
            str(valuation_date),
            round(float(st.session_state.lat), 6),
            round(float(st.session_state.lon), 6),
        )
        result_type_median = type_median(
            st.session_state.selected_suburb, type_code, "median_price", sel_median
        )
        st.session_state.result = {
            "price": float(price),
            "low": float(low),
            "high": float(high),
            "suburb": st.session_state.selected_suburb,
            "type_code": type_code,
            "type_label": TYPE_LABELS[type_code],
            "rooms": int(rooms),
            "bathrooms": int(bathrooms),
            "cars": int(cars),
            "landsize": None if unknown_details else float(landsize),
            "building": None if unknown_details else float(building),
            "year_built": None if unknown_details else float(year_built),
            "distance": float(distance),
            "date": str(valuation_date),
            "method": method,
            "signature": signature,
            "suburb_median": result_type_median,
            "suburb_median_all": sel_median,
            "region": sel["region"],
            "council": sel["council"],
        }

    current_signature = (
        st.session_state.selected_suburb,
        type_code,
        float(rooms),
        float(bathrooms),
        float(cars),
        None if unknown_details else float(landsize),
        None if unknown_details else float(building),
        None if unknown_details else float(year_built),
        method,
        str(st.session_state["valuation_date"]),
        round(float(st.session_state.lat), 6),
        round(float(st.session_state.lon), 6),
    )
    result = st.session_state.get("result")
    if result and result.get("signature") != current_signature:
        st.warning("Settings changed — run the estimate again to refresh the result.")

    # Local benchmark card — fills the right column with useful context
    bench = sales[
        (sales["Suburb"] == st.session_state.selected_suburb)
        & (sales["Type"] == type_code)
    ]
    if len(bench) >= 5:
        bench_med = float(bench["Price"].median())
        bench_q1, bench_q3 = bench["Price"].quantile([0.25, 0.75])
        bench_land = bench["Landsize"].median()
        bench_build = bench["BuildingArea"].median()
        land_text = "—" if pd.isna(bench_land) else f"{bench_land:,.0f} m²"
        build_text = "—" if pd.isna(bench_build) else f"{bench_build:,.0f} m²"
        st.markdown(
            f"""
<div class="panel" style="margin-top:16px;padding:16px 18px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
        <div class="panel-title">Local benchmark</div>
        <div style="font-size:11px;color:#94A3B8;">{len(bench)} sales</div>
    </div>
    <div style="margin-top:4px;color:#64748B;font-size:12px;">Typical {rooms}-bed {TYPE_LABELS[type_code].lower()} in {st.session_state.selected_suburb}</div>
    <div style="font-size:27px;font-weight:800;color:#0F172A;letter-spacing:-.03em;margin-top:2px;">{short_money(bench_med)}</div>
    <div class="loc-mini" style="margin-top:8px;">
        <div><span>Middle 50%</span><b style="font-size:12px;">{short_money(float(bench_q1))} – {short_money(float(bench_q3))}</b></div>
        <div><span>Median land</span><b style="font-size:12px;">{land_text}</b></div>
        <div><span>Median build</span><b style="font-size:12px;">{build_text}</b></div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<div class="panel" style="margin-top:16px;padding:16px 18px;">
    <div class="panel-title">A note on the estimate</div>
    <div style="color:#64748B;font-size:12px;line-height:1.55;margin-top:5px;">
        Suburb, property type, land size and building area are the strongest signals.
        Try changing one setting at a time to see how the estimate moves.
    </div>
</div>
""",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Result section
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.markdown(
        """
<div class="section-head" style="margin-top:26px;">
    <div class="section-left">
        <div class="step-badge">03</div>
        <div><div class="section-title">Your estimate</div><div class="section-sub">A market range, not a single certainty</div></div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    price = result["price"]
    low = result["low"]
    high = result["high"]
    comp = sales[sales["Suburb"] == result["suburb"]].copy()
    comp_type = comp[comp["Type"] == result["type_code"]]
    if len(comp_type) >= 12:
        comp = comp_type
    comp_rooms = comp[
        (comp["Rooms"] >= result["rooms"] - 1) & (comp["Rooms"] <= result["rooms"] + 1)
    ]
    if len(comp_rooms) >= 10:
        comp = comp_rooms
    comp_median = float(comp["Price"].median()) if len(comp) else result["suburb_median"]

    delta = price / result["suburb_median"] - 1 if result["suburb_median"] else 0
    if abs(delta) < 0.02:
        chip_class, chip_text = "chip-flat", "In line with the suburb median"
    elif delta > 0:
        chip_class, chip_text = "chip-up", f"{delta:+.0%} vs suburb median"
    else:
        chip_class, chip_text = "chip-down", f"{delta:+.0%} vs suburb median"

    per_sqm = price / result["building"] if result.get("building") else None

    est_col, chart_col = st.columns([0.84, 1.16], gap="large")

    with est_col:
        st.markdown(
            f"""
<div class="estimate-card">
    <div class="estimate-top"><span class="live-dot" style="background:#94A3B8;"></span> Model estimate · {result['date']}</div>
    <div class="estimate-label">Estimated market value</div>
    <div class="estimate-price">{money(price)}</div>
    <div class="estimate-range">Likely range <b>{short_money(low)} – {short_money(high)}</b> · 80% error band</div>
    <div class="estimate-divider"></div>
    <div class="estimate-grid">
        <div><span>Location</span><b>{result['suburb']}</b></div>
        <div><span>Property</span><b>{result['rooms']} bed {result['type_label'].lower()}</b></div>
        <div><span>Land</span><b>{'—' if result.get('landsize') is None else f"{result['landsize']:,.0f} m²"}</b></div>
    </div>
    <div class="estimate-note">About 8 in 10 estimates on unseen sales land inside this band. The model's average error is ±{TEST_METRICS['MAPE']:.0f}%.</div>
</div>
<div class="mini-grid">
    <div class="mini-card"><span>Type median</span><b>{short_money(result['suburb_median'])}</b><small>{result['type_label']} · {result['suburb']}</small></div>
    <div class="mini-card"><span>Price / m²</span><b>{'—' if per_sqm is None else money(per_sqm)}</b><small>{'Add a building area' if per_sqm is None else 'building area'}</small></div>
    <div class="mini-card"><span>Typical error</span><b>±{TEST_METRICS['MAPE']:.0f}%</b><small>on unseen sales</small></div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='margin-top:12px;'><span class='{chip_class}'>{chip_text}</span></div>",
            unsafe_allow_html=True,
        )

    with chart_col:
        with st.container(border=True):
            st.markdown(
                f"""
<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:4px 4px 0;">
    <div class="panel-title">Comparable sales in {result['suburb']}</div>
    <div style="color:#94A3B8;font-size:11.5px;">{len(comp)} comparable sales</div>
</div>
""",
                unsafe_allow_html=True,
            )

            hist_fig = base_fig(height=300)
            hist_fig.add_trace(
                go.Histogram(
                    x=comp["Price"],
                    nbinsx=26,
                    marker=dict(color="#C7D2FE", line=dict(color="white", width=1)),
                    hovertemplate="Sold for $%{x:,.0f}<br>%{y} homes<extra></extra>",
                    name="Sales",
                )
            )
            p25, p75 = comp["Price"].quantile([0.25, 0.75])
            hist_fig.add_vrect(
                x0=p25,
                x1=p75,
                fillcolor="#E0E7FF",
                opacity=0.42,
                line_width=0,
                layer="below",
            )
            hist_fig.add_vline(x=price, line_color="#6D5DF6", line_width=3)
            hist_fig.add_vline(
                x=comp_median, line_color="#94A3B8", line_width=1.4, line_dash="dash"
            )
            hist_fig.add_annotation(
                x=price,
                y=1.0,
                yref="paper",
                text="Your estimate",
                showarrow=False,
                font=dict(color="#4F46E5", size=11, family="Inter"),
                bgcolor="#EEF2FF",
                borderpad=4,
                yshift=8,
            )
            hist_fig.add_annotation(
                x=comp_median,
                y=1.0,
                yref="paper",
                text=f"Local median {short_money(comp_median)}",
                showarrow=False,
                font=dict(color="#64748B", size=10.5, family="Inter"),
                bgcolor="#F8FAFC",
                borderpad=4,
                yshift=8,
                xshift=24,
            )
            hist_fig.update_xaxes(tickprefix="$", tickformat=",.0f")
            hist_fig.update_yaxes(title="")
            hist_fig.update_layout(showlegend=False, bargap=0.05)
            st.plotly_chart(
                hist_fig, use_container_width=True, config={"displayModeBar": False}
            )
            st.caption(
                f"Comparables: {result['type_label'].lower()} sales in {result['suburb']} "
                f"with {max(1, result['rooms'] - 1)}–{result['rooms'] + 1} bedrooms. "
                "Shaded band = middle 50% of local sales."
            )

elif result is None:
    # Pre-result teaser: show the selected suburb's market at a glance
    st.markdown(
        """
<div class="section-head" style="margin-top:26px;">
    <div class="section-left">
        <div class="step-badge">03</div>
        <div><div class="section-title">Your estimate will appear here</div><div class="section-sub">Pin a location, tune the details, then run the valuation</div></div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )
    col_a, col_b = st.columns([0.84, 1.16], gap="large")
    with col_a:
        st.markdown(
            f"""
<div class="empty-result">
    <div class="empty-icon">ESTIMATE</div>
    <b>Ready when you are</b>
    <span>Choose a suburb or click the map, describe the property on the right, and press
    “Estimate my property”.</span>
</div>
<div class="loc-mini" style="margin-top:12px;">
    <div><span>Type median</span><b>{short_money(type_median(st.session_state.selected_suburb, map_type_code, 'median_price', float(suburb_lookup.loc[st.session_state.selected_suburb, 'median_price'])))}</b></div>
    <div><span>Region</span><b>{suburb_lookup.loc[st.session_state.selected_suburb, 'region'].replace(' Metropolitan', '')}</b></div>
    <div><span>Median distance</span><b>{float(suburb_lookup.loc[st.session_state.selected_suburb, 'median_distance']):.1f} km</b></div>
</div>
""",
            unsafe_allow_html=True,
        )
    with col_b:
        local_all = sales[sales["Suburb"] == st.session_state.selected_suburb]
        local_type = local_all[local_all["Type"] == map_type_code]
        local = local_type if len(local_type) >= 10 else local_all
        chart_scope = (
            f"{map_type_label} sale prices"
            if len(local_type) >= 10
            else "Sale prices · all property types"
        )
        if len(local):
            teaser = base_fig(height=330)
            teaser.add_trace(
                go.Histogram(
                    x=local["Price"],
                    nbinsx=26,
                    marker=dict(color="#C7D2FE", line=dict(color="white", width=1)),
                    hovertemplate="Sold for $%{x:,.0f}<br>%{y} homes<extra></extra>",
                )
            )
            med = float(local["Price"].median())
            teaser.add_vline(x=med, line_color="#6D5DF6", line_width=2.5)
            teaser.add_annotation(
                x=med,
                y=1.0,
                yref="paper",
                text=f"Median {short_money(med)}",
                showarrow=False,
                font=dict(color="#4F46E5", size=11, family="Inter"),
                bgcolor="#EEF2FF",
                borderpad=4,
                yshift=8,
            )
            teaser.update_xaxes(tickprefix="$", tickformat=",.0f")
            teaser.update_layout(
                showlegend=False,
                title=dict(
                    text=f"{chart_scope} in {st.session_state.selected_suburb}",
                    font=dict(size=14, color="#0F172A"),
                ),
            )
            with st.container(border=True):
                st.plotly_chart(
                    teaser, use_container_width=True, config={"displayModeBar": False}
                )


# ---------------------------------------------------------------------------
# Insights & model tabs
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="section-head" style="margin-top:30px;">
    <div class="section-left">
        <div class="step-badge">04</div>
        <div><div class="section-title">Explore the market</div><div class="section-sub">Context behind the number</div></div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

tab_market, tab_model, tab_how = st.tabs(
    ["Market insights", "Model performance", "How it works"]
)

with tab_market:
    top = suburbs.nlargest(12, "median_price").sort_values("median_price")
    bar_fig = base_fig(height=390)
    bar_fig.add_trace(
        go.Bar(
            x=top["median_price"],
            y=top["Suburb"],
            orientation="h",
            marker=dict(
                color=top["median_price"],
                colorscale=[[0, "#A5B4FC"], [0.55, "#8B5CF6"], [1, "#4C1D95"]],
                line=dict(width=0),
            ),
            hovertemplate="<b>%{y}</b><br>Median $%{x:,.0f}<extra></extra>",
        )
    )
    bar_fig.update_xaxes(tickprefix="$", tickformat="~s")
    bar_fig.update_layout(
        title=dict(text="Most expensive suburbs · median sale price", font=dict(size=14, color="#0F172A")),
        showlegend=False,
    )
    st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})

    region_stats = (
        sales.groupby("Regionname")
        .agg(median_price=("Price", "median"), sales=("Price", "size"))
        .reset_index()
        .sort_values("median_price")
    )
    region_fig = base_fig(height=340)
    region_fig.add_trace(
        go.Bar(
            x=region_stats["Regionname"].str.replace(" Metropolitan", "", regex=False),
            y=region_stats["median_price"],
            marker=dict(color="#7DD3FC", line=dict(width=0)),
            hovertemplate="<b>%{x}</b><br>Median $%{y:,.0f}<extra></extra>",
        )
    )
    region_fig.update_yaxes(tickprefix="$", tickformat="~s")
    region_fig.update_layout(
        title=dict(text="Median price by region", font=dict(size=14, color="#0F172A")),
        showlegend=False,
    )
    st.plotly_chart(region_fig, use_container_width=True, config={"displayModeBar": False})

    scatter_fig = base_fig(height=420)
    scatter_fig.add_trace(
        go.Scatter(
            x=suburbs["median_distance"],
            y=suburbs["median_price"],
            mode="markers",
            marker=dict(
                size=np.clip(suburbs["sales"] / 12, 5, 18),
                color=suburbs["median_price"],
                colorscale="Viridis",
                showscale=False,
                opacity=0.72,
                line=dict(width=0),
            ),
            text=suburbs["Suburb"],
            customdata=np.stack([suburbs["sales"], suburbs["region"]], axis=1),
            hovertemplate="<b>%{text}</b><br>%{x:.1f} km from CBD<br>Median $%{y:,.0f}<br>"
            "%{customdata[0]} sales<extra></extra>",
        )
    )
    scatter_fig.update_xaxes(title="Distance to CBD (km)")
    scatter_fig.update_yaxes(title="Median sale price", tickprefix="$", tickformat="~s")
    scatter_fig.update_layout(
        title=dict(text="Distance vs price · every bubble is a suburb", font=dict(size=14, color="#0F172A")),
        showlegend=False,
    )
    st.plotly_chart(scatter_fig, use_container_width=True, config={"displayModeBar": False})

with tab_model:
    m1, m2, m3, m4 = st.columns(4)
    for col, label, value, note in [
        (m1, "R²", f"{TEST_METRICS['R2']:.3f}", "variance explained"),
        (m2, "MAE", f"${TEST_METRICS['MAE'] / 1000:,.0f}k", "average error"),
        (m3, "RMSE", f"${TEST_METRICS['RMSE'] / 1000:,.0f}k", "penalises big misses"),
        (m4, "MAPE", f"{TEST_METRICS['MAPE']:.1f}%", "typical percentage error"),
    ]:
        col.markdown(
            f"""
<div class="stat-card" style="margin-bottom:14px;">
    <div class="label">{label}</div>
    <div class="value">{value}</div>
    <div class="sub">{note}</div>
</div>
""",
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        sample = preds.sample(min(1400, len(preds)), random_state=0)
        perf = base_fig(height=430)
        perf.add_trace(
            go.Scattergl(
                x=sample["actual"],
                y=sample["predicted"],
                mode="markers",
                marker=dict(color="#818CF8", size=5, opacity=0.45, line=dict(width=0)),
                hovertemplate="Actual $%{x:,.0f}<br>Predicted $%{y:,.0f}<extra></extra>",
            )
        )
        lim = float(max(sample["actual"].max(), sample["predicted"].max()))
        perf.add_trace(
            go.Scatter(
                x=[0, lim],
                y=[0, lim],
                mode="lines",
                line=dict(color="#0F172A", width=1.5, dash="dash"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        perf.update_xaxes(title="Actual sale price", tickprefix="$", tickformat="~s")
        perf.update_yaxes(title="Predicted price", tickprefix="$", tickformat="~s")
        perf.update_layout(
            title=dict(text="Actual vs predicted · hold-out test set", font=dict(size=14, color="#0F172A")),
            showlegend=False,
        )
        st.plotly_chart(perf, use_container_width=True, config={"displayModeBar": False})
    with right:
        if importance is not None:
            def pretty_feature(name: str) -> str:
                fixed = {
                    "num__Lattitude": "Latitude",
                    "num__Longtitude": "Longitude",
                    "num__Distance": "Distance to CBD",
                    "num__Propertycount": "Suburb size",
                    "num__BuildingArea_log": "Building area",
                    "num__Landsize_log": "Land size",
                    "num__Rooms": "Bedrooms",
                    "num__YearBuilt": "Year built",
                    "num__Bathroom": "Bathrooms",
                    "num__Car": "Car spaces",
                    "num__DaysSince": "Market timing",
                    "num__SaleMonth": "Seasonality",
                    "target__Suburb": "Suburb (encoded)",
                    "target__SellerG": "Agency (encoded)",
                }
                if name in fixed:
                    return fixed[name]
                if name.startswith("onehot__Type_"):
                    value = name.rsplit("_", 1)[-1]
                    return f"Type: {TYPE_LABELS.get(value, value)}"
                if name.startswith("onehot__Method_"):
                    value = name.rsplit("_", 1)[-1]
                    return f"Sale method: {value}"
                if name.startswith("onehot__Regionname_"):
                    return "Region: " + name.replace("onehot__Regionname_", "")
                if name.startswith("onehot__CouncilArea_"):
                    return "Council: " + name.replace("onehot__CouncilArea_", "")
                return name.replace("num__", "").replace("_", " ").title()

            imp = importance.head(10).copy()
            imp["label"] = imp["feature"].map(pretty_feature)
            imp_fig = base_fig(height=430)
            imp_fig.add_trace(
                go.Bar(
                    x=imp["importance"],
                    y=imp["label"],
                    orientation="h",
                    marker=dict(color="#A78BFA", line=dict(width=0)),
                    hovertemplate="%{y}<br>%{x:.3f} importance<extra></extra>",
                )
            )
            imp_fig.update_layout(
                title=dict(text="Top 10 model signals", font=dict(size=14, color="#0F172A")),
                showlegend=False,
            )
            st.plotly_chart(imp_fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            f"Hold-out set: {TEST_METRICS['n_test']:,} sales never seen during training. "
            f"Baseline (predict the train median) has a MAPE of {TEST_METRICS['baseline_MAPE']:.0f}%."
        )

with tab_how:
    st.markdown(
        f"""
<div class="panel" style="padding:26px;">
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;">
        <div>
            <div class="step-badge">01</div>
            <div style="font-weight:800;color:#0F172A;margin-top:10px;font-size:14px;">Pin a location</div>
            <div style="color:#7C8AA0;font-size:12px;line-height:1.55;margin-top:4px;">Your click is matched to the nearest of {metadata['n_suburbs']} Melbourne suburbs. Latitude, longitude, region, council and distance to the CBD are filled automatically.</div>
        </div>
        <div>
            <div class="step-badge">02</div>
            <div style="font-weight:800;color:#0F172A;margin-top:10px;font-size:14px;">Describe the home</div>
            <div style="color:#7C8AA0;font-size:12px;line-height:1.55;margin-top:4px;">Property type, bedrooms, bathrooms, car spaces, land and building area. Missing details are imputed from similar homes in the same suburb and type.</div>
        </div>
        <div>
            <div class="step-badge">03</div>
            <div style="font-weight:800;color:#0F172A;margin-top:10px;font-size:14px;">Clean & encode</div>
            <div style="color:#7C8AA0;font-size:12px;line-height:1.55;margin-top:4px;">Outliers are capped, land and building areas are log-transformed, and suburb / agency are target-encoded — exactly the preprocessing used in the notebook.</div>
        </div>
        <div>
            <div class="step-badge">04</div>
            <div style="font-weight:800;color:#0F172A;margin-top:10px;font-size:14px;">Predict & explain</div>
            <div style="color:#7C8AA0;font-size:12px;line-height:1.55;margin-top:4px;">A 200-tree Random Forest predicts log(price). The range is calibrated on the hold-out errors, and local sales provide the comparison chart.</div>
        </div>
    </div>
</div>

<div class="stat-grid" style="grid-template-columns:repeat(3,1fr);margin-top:16px;">
    <div class="stat-card"><div class="label">Training data</div><div class="value">{metadata['n_rows']:,}</div><div class="sub">clean sales · {metadata['market_start']} to {metadata['market_end']}</div></div>
    <div class="stat-card"><div class="label">Cross-validation R²</div><div class="value">{metadata['cv_r2']:.3f}</div><div class="sub">5-fold, training set only</div></div>
    <div class="stat-card"><div class="label">vs baseline</div><div class="value">{TEST_METRICS['baseline_MAPE'] - TEST_METRICS['MAPE']:.0f} pts</div><div class="sub">lower MAPE than predicting the median</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.info(
        "**This is a data-science demo, not a professional valuation.** "
        "The model was trained on 2016–2017 auction records and does not know about "
        "renovations, views, school catchments or the current market. Use it to explore "
        "relative prices, not to make a financial decision."
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="footer">
    <b>Melbourne Home Value Explorer</b> · Built from <i>Melbourne_project_last_step.ipynb</i> ·
    Random Forest · {metadata['n_rows']:,} sales · {metadata['n_suburbs']} suburbs.
    Predictions are in 2016–2017 Australian dollars and are indicative only.<br>
    Model trained {metadata['trained_at'].replace('T', ' ')} · Hold-out R² {TEST_METRICS['R2']:.3f} ·
    MAE ${TEST_METRICS['MAE']:,.0f} · MAPE {TEST_METRICS['MAPE']:.1f}%.
</div>
""",
    unsafe_allow_html=True,
)

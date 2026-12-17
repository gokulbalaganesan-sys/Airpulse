"""Shared AirPulse look. Call apply_theme() on every page, after set_page_config."""
import streamlit as st

# CPCB AQI bands: name, range, fill colour, text colour
BANDS = [
    ("Good", "0–50", "#00C853", "#04210F"),
    ("Satisfactory", "51–100", "#AEEA00", "#1B2400"),
    ("Moderate", "101–200", "#FFEA00", "#2A2600"),
    ("Poor", "201–300", "#FF9100", "#2B1700"),
    ("Very Poor", "301–400", "#FF1744", "#FFFFFF"),
    ("Severe", "401+", "#8E0038", "#FFFFFF"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&family=JetBrains+Mono:wght@700&display=swap');
:root {
  --bg:#0B0F19; --card:#131B2E; --text:#F8FAFC; --muted:#94A3B8;
  --accent:#06B6D4; --success:#10B981; --danger:#F43F5E;
  --line:rgba(255,255,255,.08); --radius:16px;
}
.stApp {background:var(--bg); color:var(--text);}
.stApp, .stApp p, .stApp label, .stApp li, h1, h2, h3 {font-family:'Plus Jakarta Sans',sans-serif !important;}
h1, h2, h3 {color:var(--text) !important;}
h3 {margin-top:1.5rem;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:var(--card); border-right:1px solid var(--line);}

.hero {padding:3.5rem 2rem; border-radius:var(--radius); border:1px solid var(--line);
  background:radial-gradient(circle at 90% 0%, color-mix(in srgb,var(--accent) 35%,transparent), transparent 60%), var(--card);}
.hero h1 {font-size:clamp(3rem,8vw,5.5rem); font-weight:800; line-height:1; margin:0; padding:0;}
.hero p {font-size:1.2rem; color:var(--muted); max-width:34rem; margin:1rem 0 0;}

.scale {display:grid; grid-template-columns:repeat(6,1fr); gap:8px;}
.scale div {padding:1rem .5rem; border-radius:12px; text-align:center; font-weight:800; transition:all .2s ease;}
.scale div:hover {transform:translateY(-2px); filter:brightness(1.1);}
.scale span {display:block; font:700 .85rem 'JetBrains Mono',monospace; font-variant-numeric:tabular-nums;}
@media (max-width:700px) {.scale {grid-template-columns:repeat(2,1fr);} .hero {padding:2rem 1.5rem;}}

div[data-testid="stMetric"] {background:var(--card); border:1px solid var(--line);
  border-radius:var(--radius); padding:24px; transition:all .2s ease;}
div[data-testid="stMetric"]:hover {transform:translateY(-2px); border-color:var(--accent);
  box-shadow:0 8px 24px color-mix(in srgb,var(--accent) 25%,transparent);}
div[data-testid="stMetricLabel"] p {color:var(--muted);}
div[data-testid="stMetricValue"] {color:var(--accent); font-family:'JetBrains Mono',monospace; font-variant-numeric:tabular-nums;}
div[data-testid="stAlert"] {border:1px solid var(--line); border-radius:var(--radius);}

.stButton button, .stDownloadButton button {background:var(--accent); color:var(--bg);
  font-weight:800; border:0; border-radius:12px; transition:all .2s ease;}
.stButton button:hover, .stDownloadButton button:hover {color:var(--bg); transform:translateY(-2px); filter:brightness(1.15);}
.stButton button:active, .stDownloadButton button:active {transform:scale(.98);}
.stButton button p, .stDownloadButton button p {color:inherit;}
button:focus-visible, a:focus-visible {outline:3px solid var(--accent) !important; outline-offset:2px;}
@media (prefers-reduced-motion:reduce) {* {transition:none !important;}}
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


def aqi_scale():
    cells = "".join(
        f'<div style="background:{bg};color:{fg}">{name}<span>{rng}</span></div>'
        for name, rng, bg, fg in BANDS
    )
    st.markdown(f'<div class="scale">{cells}</div>', unsafe_allow_html=True)

"""Diseño, datos y recursos visuales compartidos por las páginas."""
from pathlib import Path
from html import escape
import base64
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
ASSETS = ROOT / "assets"
RED, INK, GREY = "#FF4B44", "#00001B", "#667085"
# Paletas propuestas para gráficos; no son manuales de marca oficiales.
CLUBS = {
    83:("#A50044","#004D98"),3468:("#7364A7","#E2C46E"),
    7980:("#CB3524","#272E61"),485:("#008E53","#CDEBDD"),
    594:("#0067B1","#D9E9F7"),9818:("#008C4A","#18241D"),
    676:("#D71920","#F5C9CB"),13258:("#EE252B","#242424"),
    2975:("#0055A5","#D9E8FA"),3477:("#B58B00","#FFE500"),
    528:("#007FC8","#CFEAFF"),429:("#005DAA","#DCEBFA"),
    459:("#B90F28","#172C51"),36:("#4299C7","#A8DDF3"),
    3457:("#8A2048","#174A8B"),377:("#DF2534","#222222"),
    214:("#E56A18","#222222"),106:("#1453A3","#A7C9F0"),
    1099:("#008147","#D5E9DA"),126:("#167CB4","#BEE3F5"),
}

def club_color(club_id, secondary=False):
    try:
        return CLUBS.get(int(club_id), (RED, INK))[int(secondary)]
    except (ValueError, TypeError, OverflowError):
        return (RED, INK)[int(secondary)]

@st.cache_data(show_spinner=False)
def _read(name, modified):
    return pd.read_csv(DATA / name)

def load(name):
    path = DATA / name
    if not path.is_file():
        st.error(f"Falta {name}. Ejecuta python main.py primero.")
        st.stop()
    return _read(name, path.stat().st_mtime_ns)

def matches():
    df = load("matches_current.csv")
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    # Los CSV no conservan tipos booleanos de forma explícita.
    played = df["played"].astype(str).str.lower().str.strip()
    if not played.isin(["true", "false", "1", "0"]).all():
        st.error("La columna played contiene valores no reconocidos.")
        st.stop()
    df["played"] = played.isin(["true", "1"])
    return df

def standings():
    return load("standings_clean.csv").sort_values("rank")

def players():
    df = load("players_clean.csv")
    df["contributions_per_90"] = (df["goals"]+df["assists"]).div(df["minutes"].where(df["minutes"]>0))*90
    df["label"] = df["player"] + " · " + df["club"]
    return df

def apply_style():
    st.html(ASSETS / "dashboard.css")

def brand_uri(name):
    path = ASSETS / "brand" / name
    if not path.is_file():
        return ""
    mime = "jpeg" if path.suffix == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def sidebar_brand():
    logo = brand_uri("laliga_wordmark.png")
    art = f'<img src="{logo}" alt="LaLiga EA Sports">' if logo else ''
    st.html(f'<div class="la-side-brand">{art}<strong>LALIGA ANALYTICS</strong><small>FOOTBALL INTELLIGENCE</small></div><div class="la-season"><span>TEMPORADA</span><strong>2026/27</strong></div>')


def hero(kicker, title, description):
    editorial = title in ("PREDICCIONES", "EL FÚTBOL, DESDE LOS DATOS.")
    photo = brand_uri("campaign.jpg") if editorial else ""
    logo = brand_uri("laliga_wordmark.png")
    art = f'<img class="la-hero-art" src="{photo}" alt="Imagen de campaña de referencia">' if photo else ''
    brand = f'<img class="la-hero-logo" src="{logo}" alt="LaLiga EA Sports">' if logo else ''
    st.html(f'<div class="la-hero {"la-editorial" if photo else ""}">{art}{brand}<div class="la-hero-copy"><div class="la-kicker">{escape(kicker)}</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div></div>')


def image_markup(kind, ident, name, width=70):
    uri = image_uri(kind, ident)
    width = max(24, min(160, int(width)))
    if uri:
        return f'<img class="la-media" src="{uri}" alt="{escape(str(name), quote=True)}" style="width:{width}px;height:{width}px">'
    initials = "".join(x[0] for x in str(name).split()[:3]).upper()
    return f'<span class="la-media-fallback" title="Imagen no disponible" style="width:{width}px;height:{width}px">{escape(initials)}</span>'

def metric(col, key, label, value, delta=None):
    with col:
        with st.container(key=f"kpi_{key}"):
            st.metric(label, value, delta=delta)

def image_path(kind, ident):
    if pd.isna(ident):
        return None
    try:
        ident = int(ident)
    except (ValueError, TypeError, OverflowError):
        return None
    for ext in ("png", "webp", "jpg", "jpeg"):
        path = ASSETS / kind / f"{ident}.{ext}"
        if path.is_file():
            return path
    return None

def image_uri(kind, ident):
    path = image_path(kind, ident)
    if path is None:
        return None
    mime = "jpeg" if path.suffix in (".jpg", ".jpeg") else path.suffix[1:]
    return f"data:image/{mime};base64,"+base64.b64encode(path.read_bytes()).decode("ascii")

def show_image(kind, ident, name, width=70):
    st.html(f'<div class="la-media-wrap">{image_markup(kind, ident, name, width)}</div>')

def chart(fig, height=355, key=None, margin=None):
    fig.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white", font=dict(family="Arial, sans-serif",color=INK,size=12), height=height, margin=margin or dict(l=14,r=28,t=12,b=30), legend_title_text="", hoverlabel=dict(bgcolor="white",font_color=INK), transition=dict(duration=0))
    fig.update_xaxes(gridcolor="#edf0f3", zeroline=False)
    fig.update_yaxes(gridcolor="#edf0f3", zeroline=False)
    st.plotly_chart(fig, theme=None, width="stretch", key=key, config={"displaylogo":False,"responsive":True,"displayModeBar":"hover"})

def classification(df, key):
    table = df.copy()
    table["Escudo"] = table["club_id"].map(lambda v:image_uri("clubs",v))
    table["Puntos - xPTS"] = table["points"] - table["xpts"]
    table["Forma"] = table["form_last5"].fillna("").map(lambda v:" ".join({"W":"V","D":"E","L":"D"}.get(x,x) for x in str(v).split())) if "form_last5" in table else "—"
    table = table[["rank","Escudo","club","played","won","drawn","lost","goals_for","goals_against","goal_difference","points","xpts","Puntos - xPTS","Forma"]].rename(columns={"rank":"Pos","club":"Equipo","played":"PJ","won":"V","drawn":"E","lost":"D","goals_for":"GF","goals_against":"GC","goal_difference":"DG","points":"Pts","xpts":"xPTS"})
    st.dataframe(table, hide_index=True, width="stretch", key=key, row_height=44, column_config={"Escudo":st.column_config.ImageColumn("",width="small"),"xPTS":st.column_config.NumberColumn(format="%.2f"),"Puntos - xPTS":st.column_config.NumberColumn(format="%.2f")})


def number(value, decimals=0):
    if pd.isna(value):
        return '—'
    return f'{float(value):,.{decimals}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def form_markup(value):
    """Form in the source order; no inferred chronology."""
    labels={'W':('V','win'),'D':('E','draw'),'L':('D','loss')}
    return '<div class="la-form">'+''.join(f'<span class="{labels[x][1]}">{labels[x][0]}</span>' for x in str(value).upper().split() if x in labels)+'</div>'


def player_card(row, highlight='Goles', value=None):
    c=club_color(row.club_id)
    photo=image_markup('players',row.player_id,row.player,88)
    badge=image_markup('clubs',row.club_id,row.club,27)
    value=number(row.goals) if value is None else str(value)
    st.html(f'<div class="la-player-feature" style="--accent:{c}">{photo}<div class="la-player-feature-copy"><small>{badge} {escape(str(row.club))}</small><strong>{escape(str(row.player))}</strong><div class="la-stat-line">{escape(highlight)} <b>{escape(value)}</b> · Asist. <b>{number(row.assists)}</b></div></div></div>')


def profile_banner(row, player=False):
    c=club_color(row.club_id)
    c2=club_color(row.club_id,True)
    name=row.player if player else row.club
    picture=image_markup('players' if player else 'clubs',row.player_id if player else row.club_id,name,142)
    crest=image_markup('clubs',row.club_id,row.club,43) if player else ''
    subtitle=f'{row.club} · Temporada 2026/27' if player else f'Posición {int(row["rank"])} · {int(row.played)} partidos disputados'
    form='' if player else form_markup(row.get('form_last5',''))
    st.html(f'<div class="la-profile" style="--accent:{c};--accent2:{c2}"><div class="la-profile-art">{picture}</div><div class="la-profile-copy"><div class="la-profile-label">{crest} {"PLAYER PROFILE" if player else "CLUB INTELLIGENCE"}</div><h2>{escape(str(name))}</h2><p>{escape(subtitle)}</p>{form}</div></div>')

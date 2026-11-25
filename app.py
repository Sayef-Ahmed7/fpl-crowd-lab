"""FPL Crowd Lab -- run with:  streamlit run app.py"""
import json
import unicodedata
from datetime import date, datetime
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

P = Path(__file__).parent / "data" / "processed"
st.set_page_config(page_title="FPL Crowd Lab", page_icon="⚽", layout="wide",
                   initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- design tokens
MINT, INDIGO, CORAL, AMBER, GREY = "#2BD9A0", "#7C8CFF", "#FF6B6B", "#FFC857", "#5B6386"
LABELS = {
    "Template pick": {"color": INDIGO, "icon": "🛡️",
                      "help": "Widely owned **and** rated highly by the model. Owning him protects your rank."},
    "Hidden gem": {"color": MINT, "icon": "💎",
                   "help": "Rated highly by the model, owned by under 5% of managers, plays most minutes."},
    "Crowd trap": {"color": CORAL, "icon": "⚠️",
                   "help": "Being bought heavily, but recent returns ran well above his xGI and the model isn't convinced."},
}
POSITIONS = ["GK", "DEF", "MID", "FWD"]
POS_BY_TYPE = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
POS_NAME = {"GK": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
FDR = {1: "#00A86B", 2: "#2BD9A0", 3: "#8A91B4", 4: "#FF8A65", 5: "#E5484D"}
TEAM_COLORS = {"ARS": "#EF0107", "AVL": "#95BFE5", "BOU": "#DA291C", "BRE": "#E30613", "BHA": "#0057B8",
               "CHE": "#034694", "COV": "#59CBE8", "CRY": "#1B458F", "EVE": "#003399", "FUL": "#9A9A9A",
               "HUL": "#F5A12D", "IPS": "#3A64A3", "LEE": "#FFCD00", "LIV": "#C8102E", "MCI": "#6CABDD",
               "MUN": "#DA291C", "NEW": "#5A5A5A", "NFO": "#DD0000", "TOT": "#132257", "SUN": "#EB172B"}
PHOTO_URL = "https://resources.premierleague.com/premierleague25/photos/players/110x140/{code}.png"
FEATURE_NAMES = {
    "mins_r5": "Minutes (last 5)", "pts_r5": "Points (last 5)", "bps_r5": "Bonus pts system (last 5)",
    "price": "Price", "xgi90_r": "xGI per 90", "pts_per_app_season": "Pts per appearance (season)",
    "xgi_r5": "xGI (last 5)", "xgc_r5": "xG conceded (last 5)", "opp_xg_r": "Opponent xG form",
    "starts_r5": "Starts (last 5)", "opp_xga_r": "Opponent xGA form", "mins_season": "Minutes (season)",
    "xg_r5": "xG (last 5)", "xa_r5": "xA (last 5)", "was_home": "Home fixture",
    "team_xg_r": "Team xG form", "team_xga_r": "Team xGA form", "xg90_r": "xG per 90",
    "apps_season": "Appearances (season)", "cs_r5": "Clean sheets (last 5)",
    "ga_r5": "Goals + assists (last 5)", "pos_code": "Position", "saves_r5": "Saves (last 5)",
}
COEF_NAMES = {"underlying_xgi": "Underlying xGI", "luck": "Luck", "price": "Price", "ownership": "Ownership"}
PLOT_CFG = {"displayModeBar": False}

st.html("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  /* custom HTML blocks only -- never override Streamlit widgets, or Material icon ligatures render as text */
  .hero, .pcard, .callout, .insight, .sec-title, .sec-sub, .empty, .foot, .kpi, .chip, .tag,
  .phero, .mgrid, .sgrid, .h-sec { font-family: 'Inter', system-ui, sans-serif; }
  /* keep segmented-control / pill labels on one line, never overlapping */
  [data-testid="stButtonGroup"] button p { white-space: nowrap; }
  [data-testid="stButtonGroup"] > div { flex-wrap: wrap; row-gap: 6px; }
  /* the data grid's cell-preview overlay is position:fixed and gets stranded when the page scrolls;
     hide it -- clicking a row opens the player's profile instead */
  div:has(> .gdg-clip-region) { display: none !important; }
  header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2.2rem; max-width: 1320px; }

  /* hero */
  .hero { position: relative; overflow: hidden; border-radius: 20px; padding: 28px 32px 26px;
          background: radial-gradient(1200px 300px at 0% 0%, rgba(124,140,255,.35), transparent 60%),
                      radial-gradient(800px 260px at 100% 100%, rgba(43,217,160,.28), transparent 60%),
                      linear-gradient(135deg, #1A1446 0%, #121A3A 55%, #0E1F2E 100%);
          border: 1px solid rgba(255,255,255,.08); margin-bottom: 18px; }
  .hero h1 { font-size: 2.3rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 6px; color: #fff; padding: 0; }
  .hero h1 span { background: linear-gradient(90deg, #2BD9A0, #7C8CFF); -webkit-background-clip: text;
                  background-clip: text; color: transparent; }
  .hero p { color: #B9BEDA; margin: 0; max-width: 760px; line-height: 1.55; }
  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
  .chip { font-size: .78rem; font-weight: 600; padding: 4px 11px; border-radius: 999px;
          background: rgba(255,255,255,.08); color: #E8EAF6; border: 1px solid rgba(255,255,255,.1); }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 22px; }
  .kpi { background: rgba(11,15,30,.55); border: 1px solid rgba(255,255,255,.08); border-radius: 14px;
         padding: 14px 16px; backdrop-filter: blur(6px); }
  .kpi .v { font-size: 1.65rem; font-weight: 800; color: #fff; line-height: 1.1; font-variant-numeric: tabular-nums; }
  .kpi .l { font-size: .76rem; color: #9AA0C3; text-transform: uppercase; letter-spacing: .06em; margin-top: 4px; }

  /* tabs */
  .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #262E4F; }
  .stTabs [data-baseweb="tab"] { height: 46px; padding: 0 18px; border-radius: 10px 10px 0 0; font-weight: 600; }
  .stTabs [aria-selected="true"] { background: rgba(43,217,160,.08); }

  /* native metrics as cards */
  [data-testid="stMetric"] { background: #151B33; border: 1px solid #262E4F; border-radius: 14px; padding: 14px 18px; }
  [data-testid="stMetricValue"] { font-weight: 800; font-variant-numeric: tabular-nums; }

  /* pick cards (whole card is a link to the profile) */
  .sec-title { display: flex; align-items: center; gap: 10px; margin: 6px 0 10px; }
  .sec-title h3 { margin: 0; padding: 0; font-size: 1.1rem; font-weight: 700; }
  .sec-title .count { font-size: .75rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; }
  .sec-sub { color: #9AA0C3; font-size: .86rem; margin: -4px 0 12px; }
  a.pcard { display: block; text-decoration: none !important; color: inherit; cursor: pointer; }
  .pcard { background: #151B33; border: 1px solid #262E4F; border-radius: 16px; padding: 14px 16px; margin-bottom: 10px;
           border-left: 4px solid var(--c); transition: transform .15s ease, border-color .15s ease; }
  .pcard:hover { transform: translateY(-2px); border-color: var(--c); }
  .pcard .top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .pcard .name { font-weight: 700; font-size: 1.02rem; color: #fff; min-width: 0; overflow-wrap: anywhere; }
  .pcard .pts { font-weight: 800; font-size: 1.25rem; color: var(--c); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .pcard .pts small { font-size: .7rem; font-weight: 600; color: #9AA0C3; margin-left: 2px; }
  .pcard .meta { color: #9AA0C3; font-size: .8rem; margin-top: 2px; }
  .pcard .bar { height: 5px; border-radius: 99px; background: #262E4F; margin: 10px 0 8px; overflow: hidden; }
  .pcard .bar i { display: block; height: 100%; background: var(--c); border-radius: 99px; }
  .pcard .stats { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: .78rem; color: #C9CDE6; }
  .pcard .stats b { color: #fff; font-variant-numeric: tabular-nums; }
  .pcard .news { margin-top: 8px; font-size: .75rem; color: #FFC857; }
  .empty { color: #6B7299; font-size: .85rem; padding: 18px; border: 1px dashed #262E4F; border-radius: 14px; text-align: center; }

  .tag { display: inline-block; font-size: .76rem; font-weight: 700; padding: 4px 11px; border-radius: 999px; white-space: nowrap;
         color: var(--c, #E8EAF6); background: color-mix(in srgb, var(--c, #ffffff) 14%, transparent);
         border: 1px solid color-mix(in srgb, var(--c, #ffffff) 38%, transparent); }
  .callout { background: #151B33; border: 1px solid #262E4F; border-left: 4px solid var(--c); border-radius: 12px;
             padding: 12px 16px; color: #D6D9EE; font-size: .92rem; margin-top: 4px; font-family: 'Inter', sans-serif; }
  .insight { font-size: 1.02rem; line-height: 1.6; color: #D6D9EE; background: rgba(124,140,255,.08);
             border: 1px solid rgba(124,140,255,.25); border-radius: 14px; padding: 14px 18px; margin: 8px 0 18px; }

  /* player profile */
  .phero { display: flex; flex-wrap: wrap; align-items: center; gap: 22px; padding: 22px 26px; border-radius: 20px;
           border: 1px solid rgba(255,255,255,.08); margin: 4px 0 16px;
           background: radial-gradient(640px 240px at 0% 0%, color-mix(in srgb, var(--t) 50%, transparent), transparent 70%),
                       linear-gradient(135deg, #1A1446, #121A3A 60%, #0E1F2E); }
  .photo { position: relative; width: 118px; height: 150px; border-radius: 16px; overflow: hidden; flex: none;
           background: linear-gradient(160deg, color-mix(in srgb, var(--t) 70%, #0B0F1E), #0B0F1E);
           border: 1px solid rgba(255,255,255,.14); }
  .photo .ini { position: absolute; inset: 0; display: grid; place-items: center; font-size: 2rem; font-weight: 800;
                color: rgba(255,255,255,.5); }
  .photo img { position: absolute; bottom: 0; left: 50%; transform: translateX(-50%); height: 100%; width: auto; max-width: none; }
  .pinfo { flex: 1 1 280px; min-width: 0; }
  .eyebrow { color: #B9BEDA; font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }
  .pname { font-size: 2.1rem; font-weight: 500; color: #fff; line-height: 1.12; margin: 4px 0 12px; overflow-wrap: anywhere; }
  .pname b { font-weight: 800; }
  .ptags { display: flex; flex-wrap: wrap; gap: 8px; }
  .pproj { flex: none; display: flex; gap: 10px; }
  .pbox { text-align: center; background: rgba(11,15,30,.55); border: 1px solid rgba(255,255,255,.1); border-radius: 16px;
          padding: 14px 20px; min-width: 120px; }
  .pbox .v { font-size: 2.2rem; font-weight: 800; color: var(--c); line-height: 1; font-variant-numeric: tabular-nums; }
  .pbox .l { font-size: .7rem; color: #9AA0C3; text-transform: uppercase; letter-spacing: .06em; margin-top: 6px; line-height: 1.35; }
  .h-sec { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 12px; margin: 22px 0 10px; }
  .h-sec h3 { margin: 0; padding: 0; font-size: 1.12rem; font-weight: 700; color: #fff; }
  .h-sec span { color: #9AA0C3; font-size: .85rem; }
  .mgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
  .mcard { background: #151B33; border: 1px solid #262E4F; border-top: 3px solid var(--c); border-radius: 14px; padding: 12px 14px; }
  .mhead { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: .74rem; color: #9AA0C3; font-weight: 600; }
  .res { color: var(--c); font-weight: 800; white-space: nowrap; }
  .fdr { background: var(--c); color: #0B0F1E; font-weight: 800; padding: 1px 9px; border-radius: 999px; white-space: nowrap; }
  .opp { font-weight: 700; color: #fff; font-size: 1.05rem; margin-top: 6px; }
  .opp small { color: #9AA0C3; font-weight: 600; }
  .mpts { font-size: 1.9rem; font-weight: 800; color: #fff; margin: 2px 0 8px; font-variant-numeric: tabular-nums; }
  .mpts small { font-size: .72rem; color: #9AA0C3; margin-left: 3px; font-weight: 600; }
  .mstats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 8px; font-size: .7rem; color: #9AA0C3;
            text-transform: uppercase; letter-spacing: .03em; }
  .mstats b { display: block; color: #fff; font-size: .9rem; text-transform: none; letter-spacing: 0; font-variant-numeric: tabular-nums; }
  .mbar { height: 6px; border-radius: 99px; background: #262E4F; overflow: hidden; margin-bottom: 8px; }
  .mbar i { display: block; height: 100%; background: linear-gradient(90deg, #7C8CFF, #2BD9A0); border-radius: 99px; }
  .kick { font-size: .74rem; color: #9AA0C3; }
  .sgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; }
  .spanel { background: #151B33; border: 1px solid #262E4F; border-radius: 14px; padding: 14px 16px; }
  .spanel h4 { margin: 0 0 6px; padding: 0; font-size: .76rem; text-transform: uppercase; letter-spacing: .08em; color: #9AA0C3; font-weight: 700; }
  .srow { display: flex; justify-content: space-between; gap: 10px; padding: 7px 0; border-bottom: 1px solid #1F2747;
          font-size: .9rem; color: #C9CDE6; }
  .srow:last-child { border-bottom: 0; }
  .srow b { color: #fff; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .srow small { color: #7C8CFF; margin-left: 6px; font-weight: 600; font-size: .75rem; }
  .foot { color: #6B7299; font-size: .8rem; text-align: center; margin: 36px 0 8px; }
</style>
""")


# --------------------------------------------------------------------------- data
@st.cache_data
def load():
    picks = pd.read_csv(P / "picks.csv", encoding="utf-8")
    research = json.loads((P / "research.json").read_text(encoding="utf-8"))
    metrics = json.loads((P / "model_metrics.json").read_text(encoding="utf-8"))
    events = json.loads((P / "picks_meta.json").read_text(encoding="utf-8")).get("events", [])
    gw = pd.read_parquet(P / "gameweeks.parquet")
    opt = {n: pd.read_parquet(P / f"{n}.parquet") if (P / f"{n}.parquet").exists() else None
           for n in ("players", "player_gws", "projections")}
    return picks, research, metrics, events, gw, opt["players"], opt["player_gws"], opt["projections"]


if not (P / "picks.csv").exists():
    st.error("No data yet. Run `python -m src.pipeline` first.")
    st.stop()

picks, research, metrics, events, gw, players, pgws, proj = load()
picks = picks.sort_values("proj_pts", ascending=False).reset_index(drop=True)
if "team_full" not in picks:
    full = dict(zip(players.team_name, players.team_full)) if players is not None else {}
    picks["team_full"] = picks.team_name.map(full).fillna(picks.team_name)
MAX_PROJ = float(picks.proj_pts.max())
MAX_FIX = float(proj.pred_adj.max()) if proj is not None else 1.0
CUR_SEASON = gw.season.max()
updated = datetime.fromtimestamp((P / "picks.csv").stat().st_mtime).strftime("%d %b %Y, %H:%M")
latest_season = max(metrics["evaluation"])
latest_eval = metrics["evaluation"][latest_season]
GW_RANGE = f"GW {events[0]}–{events[-1]}" if len(events) > 1 else f"GW {events[0]}" if events else ""


_NO_DECOMP = str.maketrans({"Ø": "O", "ø": "o", "Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe", "ß": "ss",
                            "Ł": "L", "ł": "l", "Đ": "D", "đ": "d", "Þ": "Th", "þ": "th", "ı": "i"})


def fold(s: pd.Series) -> pd.Series:
    """Lower-case and strip accents so 'odegaard' finds 'Ødegaard' and 'liverpool' finds Liverpool."""
    return s.fillna("").map(lambda x: unicodedata.normalize("NFKD", str(x).translate(_NO_DECOMP))
                            .encode("ascii", "ignore").decode().lower())


def status(row):
    c = row.get("chance_of_playing_next_round")
    if pd.isna(c) or c >= 100:
        return "✅ Fit"
    return f"🟡 {int(c)}%" if c > 0 else "🔴 Out"


def style_fig(fig, height=360, legend=True):
    """Shared look. Title and legend get separate rows above the plot so they never overlap."""
    has_title = bool(fig.layout.title.text)
    top = (44 if has_title else 8) + (34 if legend else 0)
    fig.update_layout(height=height + (top - 36), margin=dict(l=8, r=8, t=top, b=8),
                      font=dict(family="Inter, system-ui, sans-serif", size=13),
                      hoverlabel=dict(font_family="Inter, sans-serif"),
                      title=dict(x=0, xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=8)),
                      showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(150,160,200,.12)", zeroline=False)
    return fig


def pick_card(r) -> str:
    c = LABELS.get(r["label"], {}).get("color", GREY)
    pct = max(4, min(100, r["proj_pts"] / MAX_PROJ * 100))
    news = f'<div class="news">⚑ {escape(str(r["news"]))}</div>' if isinstance(r["news"], str) and r["news"] else ""
    return f"""
    <a class="pcard" style="--c:{c}" href="?player={int(r['element'])}" target="_self" title="Open profile">
      <div class="top"><div class="name">{escape(r['web_name'])}</div>
        <div class="pts">{r['proj_pts']:.1f}<small>pts</small></div></div>
      <div class="meta">{escape(str(r['team_name']))} · {r['position']} · £{r['price']:.1f}m · {int(r['fixtures'])} fixture(s)</div>
      <div class="bar"><i style="width:{pct:.0f}%"></i></div>
      <div class="stats"><span>Owned <b>{r['own_pct']:.1f}%</b></span>
        <span>Net buys <b>{r['net_buy_pct']:+.2f}%</b></span>
        <span>Luck <b>{r['luck_last3']:+.1f}</b></span></div>{news}
    </a>"""


def footer():
    st.html('<div class="foot">FPL Crowd Lab · Data: vaastav/Fantasy-Premier-League archive and the public FPL API · '
            'Not affiliated with the Premier League.</div>')


def close_profile():
    st.query_params.clear()
    st.session_state.pop("picks_table", None)   # drop the old row selection so it can't re-open a profile


# --------------------------------------------------------------------------- player profile
def _num(v, fmt="{:.0f}", dash="—"):
    return dash if pd.isna(v) else fmt.format(v)


def _match_stats(m, pos):
    ga = int(m.goals_scored + m.assists)
    if pos == "GK":
        items = [("Mins", m.minutes), ("CS", m.clean_sheets), ("Saves", m.saves),
                 ("Conceded", m.goals_conceded), ("Bonus", m.bonus), ("BPS", m.bps)]
    elif pos == "DEF":
        items = [("Mins", m.minutes), ("CS", m.clean_sheets), ("G+A", ga),
                 ("xGI", f"{m.expected_goal_involvements:.2f}"), ("Bonus", m.bonus), ("DefCon", m.defensive_contribution)]
    else:
        items = [("Mins", m.minutes), ("Goals", m.goals_scored), ("Assists", m.assists),
                 ("xGI", f"{m.expected_goal_involvements:.2f}"), ("Bonus", m.bonus), ("Threat", f"{m.threat:.0f}")]
    return "".join(f"<span><b>{v}</b>{k}</span>" for k, v in items)


def render_profile(el: int, back: bool):
    if players is None or pgws is None or proj is None:
        st.warning("Profile data is missing. Run `python -m src.pipeline --skip-download` to build it.")
        return
    row = players[players.id == el]
    if row.empty:
        st.warning("Player not found.")
        return
    p = row.iloc[0]
    k = picks[picks.element == el]
    k = k.iloc[0] if not k.empty else None
    pos = POS_BY_TYPE.get(int(p.element_type), "MID")
    tcol = TEAM_COLORS.get(p.team_name, INDIGO)
    lab = k["label"] if k is not None and isinstance(k["label"], str) else None
    matches = pgws[pgws.element == el].sort_values(["GW", "kickoff_time"])
    fixtures = proj[proj.element == el].sort_values(["event", "kickoff_time"])
    proj_total = float(k["proj_pts"]) if k is not None else float(fixtures.pred_adj.sum())

    if back:
        st.button("Back to picks", icon=":material/arrow_back:", on_click=close_profile, type="tertiary")

    # ---- header card
    try:
        bd = date.fromisoformat(str(p.birth_date)[:10])
        t = date.today()
        age = t.year - bd.year - ((t.month, t.day) < (bd.month, bd.day))
    except ValueError:
        age = None
    st_text = status(p)
    st_color = MINT if st_text.startswith("✅") else AMBER if st_text.startswith("🟡") else CORAL
    tags = [f'<span class="tag" style="--c:{LABELS[lab]["color"]}">{LABELS[lab]["icon"]} {lab}</span>' if lab else "",
            f'<span class="tag" style="--c:{st_color}">{st_text}</span>',
            f'<span class="tag">£{p.price:.1f}m</span>',
            f'<span class="tag">Age {age}</span>' if age else "",
            '<span class="tag" style="--c:#FFC857">🎯 First-choice penalties</span>' if p.penalties_order == 1 else ""]
    news = (f'<div style="margin-top:10px;color:#FFC857;font-size:.88rem">⚑ {escape(p.news)}</div>'
            if isinstance(p.news, str) and p.news else "")
    initials = "".join(w[0] for w in f"{p.first_name} {p.second_name}".split()[:2]).upper()
    st.html(f"""
    <div class="phero" style="--t:{tcol}">
      <div class="photo"><div class="ini">{escape(initials)}</div>
        <img src="{PHOTO_URL.format(code=int(p.code))}" alt="" loading="lazy"></div>
      <div class="pinfo">
        <div class="eyebrow">{escape(str(p.team_full))} · {POS_NAME[pos]}</div>
        <div class="pname">{escape(str(p.first_name))} <b>{escape(str(p.second_name))}</b></div>
        <div class="ptags">{''.join(tags)}</div>{news}
      </div>
      <div class="pproj">
        <div class="pbox" style="--c:{MINT}"><div class="v">{proj_total:.1f}</div><div class="l">Projected pts<br>{GW_RANGE}</div></div>
        <div class="pbox" style="--c:{INDIGO}"><div class="v">{p.total_points}</div><div class="l">Season pts<br>{CUR_SEASON}</div></div>
      </div>
    </div>""")

    # ---- KPI row
    net = int(p.transfers_in_event - p.transfers_out_event)
    m = st.columns(6)
    m[0].metric("Form", f"{p.form:.1f}", help="Average points per match over the last 30 days")
    m[1].metric("Points per game", f"{p.points_per_game:.1f}")
    m[2].metric("Price", f"£{p.price:.1f}m", f"{p.cost_change_start / 10:+.1f} since start")
    m[3].metric("Owned", f"{p.selected_by_percent:.1f}%", f"{net:+,} this GW")
    m[4].metric("ICT index", f"{p.ict_index:.1f}", f"#{p.ict_index_rank} overall", delta_color="off",
                help="Influence + Creativity + Threat, FPL's combined attacking involvement score")
    m[5].metric("Threat", f"{p.threat:.0f}", f"#{p.threat_rank_type} among {pos}s", delta_color="off",
                help="FPL's measure of how likely a player is to score, based on shot positions and frequency")

    # ---- last 3 games / next 3 gameweeks
    last3 = matches.tail(3).iloc[::-1]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.html(f'<div class="h-sec"><h3>Last 3 games</h3>'
                f'<span>{int(last3.total_points.sum())} pts · {int(last3.minutes.sum())} mins</span></div>')
        cards = []
        for _, g in last3.iterrows():
            gf, ga = (g.team_h_score, g.team_a_score) if g.was_home else (g.team_a_score, g.team_h_score)
            res, rc = ("W", MINT) if gf > ga else ("D", AMBER) if gf == ga else ("L", CORAL)
            cards.append(f"""<div class="mcard" style="--c:{rc}">
              <div class="mhead"><span>GW {int(g.GW)}</span><span class="res">{res} {int(gf)}–{int(ga)}</span></div>
              <div class="opp">{escape(str(g.opponent))} <small>({'H' if g.was_home else 'A'})</small></div>
              <div class="mpts">{int(g.total_points)}<small>pts</small></div>
              <div class="mstats">{_match_stats(g, pos)}</div></div>""")
        st.html(f'<div class="mgrid">{"".join(cards)}</div>' if cards else '<div class="empty">No matches yet</div>')
    with c2:
        st.html(f'<div class="h-sec"><h3>Next {len(events)} gameweeks</h3>'
                f'<span>{fixtures.pred_adj.sum():.1f} pts projected</span></div>')
        cards = []
        for _, f in fixtures.iterrows():
            d = int(f.difficulty) if pd.notna(f.difficulty) else 3
            when = pd.to_datetime(f.kickoff_time, utc=True, errors="coerce")
            when = when.strftime("%a %d %b · %H:%M UTC") if pd.notna(when) else ""
            pct = max(4, min(100, f.pred_adj / MAX_FIX * 100))
            cards.append(f"""<div class="mcard" style="--c:{FDR[d]}">
              <div class="mhead"><span>GW {int(f.event)}</span><span class="fdr">FDR {d}</span></div>
              <div class="opp">{escape(str(f.opponent))} <small>({'H' if f.was_home else 'A'})</small></div>
              <div class="mpts">{f.pred_adj:.1f}<small>proj. pts</small></div>
              <div class="mbar"><i style="width:{pct:.0f}%"></i></div>
              <div class="kick">{when}</div></div>""")
        st.html(f'<div class="mgrid">{"".join(cards)}</div>' if cards else '<div class="empty">No upcoming fixtures</div>')
    st.caption("FDR = FPL fixture difficulty (1 easiest, 5 hardest). Projections already account for FPL's availability flag.")

    if k is not None:
        st.html(f'<div class="callout" style="--c:{LABELS.get(lab, {}).get("color", GREY)}">'
                f'💡 <b>Model view:</b> {escape(str(k["reason"]))}</div>')

    # ---- season stats
    st.html(f'<div class="h-sec"><h3>Season stats</h3><span>{CUR_SEASON} · {p.minutes:,} mins · {p.starts} starts</span></div>')

    def panel(title, rows):
        body = "".join(f'<div class="srow"><span>{k_}</span><b>{v}{f"<small>{r}</small>" if r else ""}</b></div>'
                       for k_, v, r in rows)
        return f'<div class="spanel"><h4>{title}</h4>{body}</div>'

    attack = panel("Attack", [
        ("Goals", p.goals_scored, ""), ("Expected goals (xG)", f"{p.expected_goals:.2f}", ""),
        ("xG per 90", f"{p.expected_goals_per_90:.2f}", ""),
        ("Threat", f"{p.threat:.0f}", f"#{p.threat_rank_type} {pos}"),
        ("Penalty order", _num(p.penalties_order), "")])
    create = panel("Creativity & influence", [
        ("Assists", p.assists, ""), ("Expected assists (xA)", f"{p.expected_assists:.2f}", ""),
        ("xGI per 90", f"{p.expected_goal_involvements_per_90:.2f}", ""),
        ("Creativity", f"{p.creativity:.0f}", f"#{p.creativity_rank_type} {pos}"),
        ("Influence", f"{p.influence:.0f}", f"#{p.influence_rank_type} {pos}")])
    defend = panel("Defence", [
        ("Clean sheets", p.clean_sheets, ""), ("Goals conceded", p.goals_conceded, ""),
        ("xG conceded", f"{p.expected_goals_conceded:.2f}", ""),
        ("Saves", p.saves, "") if pos == "GK" else ("Defensive contributions", p.defensive_contribution, ""),
        ("Minutes per start", _num(p.minutes / p.starts) if p.starts else "—", "")])
    bonus = panel("Bonus & discipline", [
        ("Bonus points", p.bonus, ""), ("BPS", p.bps, ""), ("Dream Team apps", p.dreamteam_count, ""),
        ("Yellow / red cards", f"{p.yellow_cards} / {p.red_cards}", ""),
        ("Value (pts per £m)", f"{p.value_season:.1f}", "")])
    st.html(f'<div class="sgrid">{attack}{create}{defend}{bonus}</div>')

    # ---- charts
    st.html('<div class="h-sec"><h3>Gameweek trends</h3><span>Hover a bar for details</span></div>')
    h = matches.groupby("GW").agg(pts=("total_points", "sum"), xgi=("expected_goal_involvements", "sum"),
                                  mins=("minutes", "sum"), threat=("threat", "sum"),
                                  creativity=("creativity", "sum"), influence=("influence", "sum"))
    t1, t2, t3 = st.tabs(["Points & xGI", "Threat · Creativity · Influence", "Ownership & transfers"])
    with t1:
        fig = go.Figure([
            go.Bar(x=h.index, y=h.pts, name="Points", marker_color=INDIGO, opacity=.85, customdata=h.mins,
                   hovertemplate="GW %{x}: <b>%{y}</b> pts · %{customdata} mins<extra></extra>"),
            go.Scatter(x=h.index, y=h.xgi, name="xGI", yaxis="y2", mode="lines+markers",
                       line=dict(color=MINT, width=3, shape="spline"), marker=dict(size=6),
                       hovertemplate="GW %{x}: <b>%{y:.2f}</b> xGI<extra></extra>")])
        fig.update_layout(yaxis=dict(title="Points"),
                          yaxis2=dict(title="xGI", overlaying="y", side="right", showgrid=False, rangemode="tozero"))
        fig.update_xaxes(title="Gameweek", dtick=1)
        st.plotly_chart(style_fig(fig, height=340), width="stretch", config=PLOT_CFG)
    with t2:
        fig = go.Figure([
            go.Bar(x=h.index, y=h[c], name=c.title(), marker_color=col,
                   hovertemplate=f"GW %{{x}}: <b>%{{y:.0f}}</b> {c}<extra></extra>")
            for c, col in (("threat", CORAL), ("creativity", AMBER), ("influence", INDIGO))])
        fig.update_layout(barmode="group", bargap=.25)
        fig.update_xaxes(title="Gameweek", dtick=1)
        st.plotly_chart(style_fig(fig, height=340), width="stretch", config=PLOT_CFG)
    with t3:
        o = gw[(gw.season == CUR_SEASON) & (gw.element == el)].sort_values("GW").set_index("GW")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=o.index, y=o.net_buy_pct, name="Net transfers (% mgrs)",
                             marker_color=[MINT if v >= 0 else CORAL for v in o.net_buy_pct],
                             hovertemplate="GW %{x}: <b>%{y:+.2f}%</b> net<extra></extra>"), secondary_y=False)
        fig.add_trace(go.Scatter(x=o.index, y=o.own_pct, name="Ownership %", mode="lines",
                                 line=dict(color=AMBER, width=3, shape="spline"), fill="tozeroy",
                                 fillcolor="rgba(255,200,87,.08)",
                                 hovertemplate="GW %{x}: <b>%{y:.1f}%</b> owned<extra></extra>"), secondary_y=True)
        fig.update_yaxes(title_text="Net transfers %", secondary_y=False)
        fig.update_yaxes(title_text="Owned %", secondary_y=True, showgrid=False, rangemode="tozero")
        fig.update_xaxes(title="Gameweek", dtick=1)
        st.plotly_chart(style_fig(fig, height=340), width="stretch", config=PLOT_CFG)

    with st.expander("Full match log", icon=":material/list_alt:"):
        log = matches.assign(venue=matches.was_home.map({True: "H", False: "A", 1: "H", 0: "A"}),
                             score=matches.team_h_score.astype("Int64").astype(str) + "–" +
                                   matches.team_a_score.astype("Int64").astype(str)).iloc[::-1]
        st.dataframe(log[["GW", "opponent", "venue", "score", "minutes", "total_points", "goals_scored", "assists",
                          "expected_goals", "expected_assists", "bonus", "bps", "threat", "creativity", "influence"]],
                     hide_index=True, width="stretch", column_config={
                         "opponent": "Opp", "venue": "H/A", "score": "Score (H–A)", "minutes": "Mins",
                         "total_points": st.column_config.NumberColumn("Pts"), "goals_scored": "G", "assists": "A",
                         "expected_goals": st.column_config.NumberColumn("xG", format="%.2f"),
                         "expected_assists": st.column_config.NumberColumn("xA", format="%.2f"),
                         "bonus": "Bonus", "bps": "BPS", "threat": "Threat", "creativity": "Creat.",
                         "influence": "Infl."})


# --------------------------------------------------------------------------- routing: ?player=<id> opens a profile
_qp = st.query_params.get("player", "")
if _qp.isdigit() and players is not None and int(_qp) in set(players.id):
    render_profile(int(_qp), back=True)
    footer()
    st.stop()

# --------------------------------------------------------------------------- hero
gw_chips = "".join(f'<span class="chip">GW {e}</span>' for e in events)
n_gems = int((picks.label == "Hidden gem").sum())
st.html(f"""
<div class="hero">
  <h1>⚽ FPL <span>Crowd Lab</span></h1>
  <p>Independent projections to compare with the crowd. The model never sees ownership or transfers,
     so when it disagrees with millions of managers, that disagreement is the signal.</p>
  <div class="chips">{gw_chips}<span class="chip">🕒 Updated {updated}</span></div>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(picks):,}</div><div class="l">Players projected</div></div>
    <div class="kpi"><div class="v" style="color:{MINT}">{n_gems}</div><div class="l">Hidden gems</div></div>
    <div class="kpi"><div class="v" style="color:{CORAL}">{research['headline']['crowd_luck_to_xgi_ratio']}×</div>
         <div class="l">Crowd weight on luck vs xGI</div></div>
    <div class="kpi"><div class="v" style="color:{INDIGO}">{latest_eval['Ensemble (final)']['top20_avg_pts']:.2f}</div>
         <div class="l">Top-20 avg pts ({latest_season} test)</div></div>
  </div>
</div>
""")

tab_picks, tab_crowd, tab_player, tab_model = st.tabs(
    [":material/target: Picks", ":material/groups: Crowd vs noise",
     ":material/person_search: Player", ":material/psychology: Model"])

# --------------------------------------------------------------------------- picks
with tab_picks:
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1.4, 1.8], gap="large", vertical_alignment="bottom")
        pos = f1.pills("Position", POSITIONS, selection_mode="multi", default=POSITIONS)
        lo, hi = f2.slider("Price range (£m)", 3.5, 16.0, (3.5, 16.0), 0.5)
        query = f3.text_input("Search", placeholder="Player or team, e.g. Salah or Liverpool",
                              icon=":material/search:")

    base = picks[picks.position.isin(pos or POSITIONS) & picks.price.between(lo, hi)]
    if query.strip():
        hay = fold(base.web_name) + " " + fold(base.team_name) + " " + fold(base.team_full)
        if players is not None:   # also match first/last names, e.g. "Bukayo"
            full_name = dict(zip(players.id, players.first_name + " " + players.second_name))
            hay = hay + " " + fold(base.element.map(full_name))
        for term in fold(pd.Series([query])).iloc[0].split():
            base = base[hay.loc[base.index].str.contains(term, regex=False)]

    # spotlight cards: top 3 per label
    cols = st.columns(len(LABELS), gap="medium")
    for col, lab in zip(cols, LABELS):
        meta = LABELS[lab]
        sub = base[base.label == lab]
        with col:
            st.html(f"""<div class="sec-title"><h3>{meta['icon']} {lab}</h3>
                <span class="count" style="color:{meta['color']};background:{meta['color']}22">{len(sub)}</span></div>
                <div class="sec-sub">{meta['help'].replace('**', '')}</div>""")
            cards = "".join(pick_card(r) for _, r in sub.head(3).iterrows())
            st.html(cards or '<div class="empty">No players match these filters</div>')

    st.write("")
    SHOW = {"labelled": "All labelled", **{l: f"{LABELS[l]['icon']} {l}s" for l in LABELS}, "all": "All players"}
    t1, t2 = st.columns([3, 1], vertical_alignment="bottom")
    show = t1.segmented_control("Show", list(SHOW), default="labelled", format_func=SHOW.get) or "labelled"
    mode = t2.segmented_control("View", ["Table", "Crowd map"], default="Table") or "Table"
    if show == "labelled":
        view = base[base.label.isin(list(LABELS))]
    elif show == "all":
        view = base
    else:
        view = base[base.label == show]

    if mode == "Crowd map":
        fig = go.Figure()
        groups = [(l, LABELS[l]["color"]) for l in LABELS] + [(None, GREY)]
        for lab, color in groups:
            d = view[view.label == lab] if lab else view[view.label.isna()]
            if d.empty:
                continue
            fig.add_trace(go.Scatter(
                x=d.own_pct.clip(lower=0.05), y=d.proj_pts, mode="markers", name=lab or "Unlabelled",
                marker=dict(color=color, size=11 if lab else 7, opacity=.9 if lab else .35,
                            line=dict(width=1, color="rgba(11,15,30,.8)")),
                customdata=d[["web_name", "team_name", "position", "price", "net_buy_pct"]],
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} · %{customdata[2]}<br>"
                              "£%{customdata[3]:.1f}m · owned %{x:.1f}%<br>"
                              "Projected <b>%{y:.1f}</b> pts · net buys %{customdata[4]:+.2f}%<extra></extra>"))
        fig.add_vline(x=5, line_dash="dot", line_color="rgba(200,200,230,.35)",
                      annotation_text="5% owned", annotation_position="top")
        fig.update_xaxes(type="log", title="Ownership % (log scale)")
        fig.update_yaxes(title=f"Projected points (GW {', '.join(map(str, events))})")
        st.plotly_chart(style_fig(fig, height=500), width="stretch", config=PLOT_CFG)
        st.caption("Top-left = high projection, low ownership — where differentials live. "
                   "Bottom-right = popular players the model doubts.")
    else:
        table = view.assign(status=view.apply(status, axis=1),
                            label=view.label.map(lambda l: f"{LABELS[l]['icon']} {l}" if l in LABELS else "—"))
        event = st.dataframe(
            table[["web_name", "team_name", "position", "price", "status", "own_pct", "net_buy_pct",
                   "proj_pts", "fixtures", "label", "reason"]],
            hide_index=True, width="stretch", height=520, key="picks_table",
            on_select="rerun", selection_mode="single-row",
            column_config={
                "web_name": st.column_config.TextColumn("Player", pinned=True),
                "team_name": "Team", "position": "Pos",
                "price": st.column_config.NumberColumn("£m", format="£%.1f"),
                "status": "Status",
                "own_pct": st.column_config.ProgressColumn("Owned", format="%.1f%%", min_value=0, max_value=100),
                "net_buy_pct": st.column_config.NumberColumn("Net buys", format="%+.2f%%",
                                                             help="Net transfers this GW as % of all managers"),
                "proj_pts": st.column_config.ProgressColumn("Projected pts", format="%.1f", min_value=0,
                                                            max_value=MAX_PROJ),
                "fixtures": st.column_config.NumberColumn("Fix", help="Fixtures in the projection window"),
                "label": "Label", "reason": st.column_config.TextColumn("Why", width="large"),
            })
        d1, d2 = st.columns([4, 1], vertical_alignment="center")
        d1.caption(f"{len(view)} players · **Click a row to open the player's profile** · Projections are "
                   "probabilities, not guarantees. Check team news before you confirm transfers.")
        d2.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"), "fpl_picks.csv",
                           "text/csv", icon=":material/download:", width="stretch")

        sel_rows = [i for i in event.selection.rows if i < len(view)]
        if sel_rows and players is not None:
            st.query_params["player"] = str(int(view.iloc[sel_rows[0]]["element"]))
            st.rerun()

# --------------------------------------------------------------------------- crowd vs noise
with tab_crowd:
    q1, q2 = research["q1_transfers"]["coefs_per_1sd"], research["q2_future_points"]["coefs_per_1sd"]
    st.subheader("Does the FPL crowd chase noise?")
    st.caption(f"Based on {research['sample_rows']:,} player-gameweeks across {', '.join(research['seasons'])}. "
               "*Luck* = goals + assists minus expected goal involvement (xGI) over the previous 3 gameweeks.")

    a, b, c = st.columns(3)
    a.metric("Crowd: luck vs xGI weight", f"{research['headline']['crowd_luck_to_xgi_ratio']}×",
             help="Effect of +1 SD luck on net transfers, divided by the effect of +1 SD xGI.")
    b.metric("Reality: luck vs xGI predictive power", f"{research['headline']['future_luck_to_xgi_ratio']}×",
             help="Same ratio, but for points over the next 4 gameweeks.")
    c.metric("Correlation: luck → future points", f"{research['corr_luck_future_pts']:.3f}",
             help="Pearson correlation between recent luck and points over the next 4 gameweeks.")

    st.html(f"""<div class="insight">The crowd treats a lucky run about as seriously as genuinely good underlying
        numbers (<b style="color:{CORAL}">{research['headline']['crowd_luck_to_xgi_ratio']}×</b>), but underlying numbers
        are several times better at predicting what comes next (luck is worth only
        <b style="color:{MINT}">{research['headline']['future_luck_to_xgi_ratio']}×</b> as much).</div>""")

    def coef_fig(coefs, title, r2):
        names = list(coefs)
        vals = [coefs[k]["coef"] for k in names]
        colors = [CORAL if k == "luck" else MINT if k == "underlying_xgi" else GREY for k in names]
        sig = ["" if coefs[k]["p"] < 0.05 else " (n.s.)" for k in names]
        fig = go.Figure(go.Bar(
            x=vals, y=[COEF_NAMES.get(k, k) + s for k, s in zip(names, sig)], orientation="h",
            marker_color=colors, text=[f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False,
            customdata=[coefs[k]["p"] for k in names],
            hovertemplate="%{y}: <b>%{x:+.3f}</b><br>p = %{customdata:.2g}<extra></extra>"))
        fig.update_layout(title=dict(text=f"{title}  <span style='font-size:12px;color:#9AA0C3'>R² {r2}</span>"))
        fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        span = max(abs(v) for v in vals) * 1.35
        fig.update_xaxes(zeroline=True, zerolinecolor="rgba(200,200,230,.3)",
                         range=[min(0, min(vals)) * 1.35 - span * .05, max(0, max(vals)) * 1.35 + span * .05])
        return style_fig(fig, height=300, legend=False)

    g1, g2 = st.columns(2, gap="large")
    with g1, st.container(border=True):
        st.plotly_chart(coef_fig(q1, "What drives transfers", research["q1_transfers"]["r2"]),
                        width="stretch", config=PLOT_CFG)
    with g2, st.container(border=True):
        st.plotly_chart(coef_fig(q2, "What predicts next 4 GWs' points", research["q2_future_points"]["r2"]),
                        width="stretch", config=PLOT_CFG)
    st.caption("Bars show the effect of a +1 standard deviation change. (n.s.) = not statistically significant (p ≥ 0.05).")

    st.subheader("Each gameweek's 10 most-bought players: what happened next?")
    q3 = pd.DataFrame(research["q3_top_buys"])
    q3_x = q3.group.str.replace(" (", "<br>(", regex=False)  # wrap long category names onto two lines
    with st.container(border=True):
        fig = go.Figure([
            go.Bar(name="Avg pts, previous 3 GWs", x=q3_x, y=q3.avg_prev3, marker_color=GREY,
                   text=q3.avg_prev3.round(1), textposition="outside", cliponaxis=False),
            go.Bar(name="Avg pts, next 4 GWs", x=q3_x, y=q3.avg_next4, marker_color=MINT,
                   text=q3.avg_next4.round(1), textposition="outside", cliponaxis=False),
        ])
        fig.update_layout(barmode="group", bargap=.35)
        fig.update_yaxes(range=[0, max(q3.avg_prev3.max(), q3.avg_next4.max()) * 1.18])
        fig.update_xaxes(tickangle=0)
        st.plotly_chart(style_fig(fig, height=380), width="stretch", config=PLOT_CFG)
    st.caption("Lucky buys look great on the way in, then fall back to earth. Players who earned their points keep scoring.")

    with st.expander("Raw tables", icon=":material/table_view:"):
        coef = pd.DataFrame({"Net transfers (% managers)": {COEF_NAMES.get(k, k): v["coef"] for k, v in q1.items()},
                             "Points next 4 GWs": {COEF_NAMES.get(k, k): v["coef"] for k, v in q2.items()}})
        st.dataframe(coef, width="stretch")
        st.dataframe(q3.rename(columns={"group": "Group", "n": "Player-GWs", "avg_next4": "Avg pts next 4 GWs",
                                        "avg_prev3": "Avg pts prev 3 GWs", "avg_luck": "Avg luck"}),
                     hide_index=True, width="stretch")

# --------------------------------------------------------------------------- player
with tab_player:
    if players is None:
        st.warning("Profile data is missing. Run `python -m src.pipeline --skip-download` to build it.")
    else:
        roster = players.sort_values(["web_name", "team_name"])
        names = dict(zip(roster.id, roster.web_name + " · " + roster.team_name + " · " +
                         roster.element_type.map(POS_BY_TYPE)))
        ids = list(names)
        top = int(picks.iloc[0]["element"])
        el = st.selectbox("Player", ids, index=ids.index(top) if top in ids else 0, format_func=names.get,
                          placeholder="Search for a player…", label_visibility="collapsed")
        render_profile(int(el), back=False)

# --------------------------------------------------------------------------- model
with tab_model:
    st.subheader("How good are the projections?")
    st.caption("Walk-forward test: trained only on earlier seasons, scored on a season the model never saw. "
               "*Top-20 avg pts* = average real score of the 20 players each predictor ranked highest each gameweek.")

    ev = metrics["evaluation"]
    rows = [{"season": s, "predictor": k, **v} for s, r_ in ev.items() for k, v in r_.items() if isinstance(v, dict)]
    mdf = pd.DataFrame(rows)

    k1, k2, k3, k4 = st.columns(4)
    ens = latest_eval["Ensemble (final)"]
    form = latest_eval["Form (last-5 avg)"]
    k1.metric("MAE", f"{ens['MAE']:.2f}", f"{ens['MAE'] - form['MAE']:+.2f} vs form", delta_color="inverse")
    k2.metric("RMSE", f"{ens['RMSE']:.2f}", f"{ens['RMSE'] - form['RMSE']:+.2f} vs form", delta_color="inverse")
    k3.metric("Rank correlation", f"{ens['rank_corr']:.3f}", f"{ens['rank_corr'] - form['rank_corr']:+.3f} vs form")
    k4.metric("Top-20 avg pts", f"{ens['top20_avg_pts']:.2f}",
              f"{ens['top20_avg_pts'] - form['top20_avg_pts']:+.2f} vs form")
    st.caption(f"Ensemble on the {latest_season} test season ({latest_eval['rows']:,} player-fixtures), "
               "compared with a last-5-games form baseline.")

    metric_opts = {"top20_avg_pts": "Top-20 avg pts", "rank_corr": "Rank correlation", "MAE": "MAE", "RMSE": "RMSE"}
    sel = st.segmented_control("Metric", list(metric_opts), default="top20_avg_pts",
                               format_func=metric_opts.get, label_visibility="collapsed") or "top20_avg_pts"
    with st.container(border=True):
        palette = {"Ensemble (final)": MINT, "LightGBM": INDIGO, "Ridge": "#B48CFF",
                   "Form (last-5 avg)": GREY, "FPL xP": AMBER}
        fig = go.Figure([
            go.Bar(name=p, x=d.season, y=d[sel], marker_color=palette.get(p, GREY),
                   hovertemplate=f"{p}<br>%{{x}}: <b>%{{y:.3f}}</b><extra></extra>")
            for p, d in mdf.groupby("predictor", sort=False)])
        lower = sel in ("MAE", "RMSE")
        fig.update_layout(barmode="group", bargap=.25,
                          title=f"{metric_opts[sel]} by test season " +
                                ("(lower is better)" if lower else "(higher is better)"))
        st.plotly_chart(style_fig(fig, height=400), width="stretch", config=PLOT_CFG)
    st.caption("FPL's own xP knows injury and suspension news, which the historical test can't give our model, "
               "so its ranking score isn't a like-for-like comparison. Live picks do apply FPL's availability flags.")

    st.subheader("What the LightGBM part relies on")
    fi = pd.Series(metrics["feature_importance"]).head(12).sort_values()
    with st.container(border=True):
        fig = go.Figure(go.Bar(
            x=fi.values, y=[FEATURE_NAMES.get(k, k) for k in fi.index], orientation="h",
            marker=dict(color=fi.values, colorscale=[[0, "#2A3466"], [1, MINT]]),
            text=[f"{v:.1%}" for v in fi.values], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: <b>%{x:.1%}</b> of gain<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", title="Share of gain", range=[0, fi.max() * 1.18])
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(style_fig(fig, height=440, legend=False), width="stretch", config=PLOT_CFG)

    with st.expander("Full evaluation tables", icon=":material/table_view:"):
        for season, r_ in ev.items():
            st.markdown(f"**Test season {season}** · trained on {', '.join(r_['train_seasons'])} · {r_['rows']:,} player-fixtures")
            st.dataframe(pd.DataFrame({k: v for k, v in r_.items() if isinstance(v, dict)}).T, width="stretch")

footer()

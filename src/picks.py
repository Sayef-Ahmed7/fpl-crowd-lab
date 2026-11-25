"""Turn projections + crowd behaviour into labelled picks.

  Template pick : widely owned AND the model rates him highly -> own him (also protects your rank)
  Hidden gem    : model rates him highly, few managers own him, nailed-on minutes
  Crowd trap    : heavily bought right now, but recent returns ran well above his xGI
                  and the model does not rate him as elite
"""
import numpy as np
import pandas as pd

from .config import CROWD_WINDOW as W, PROCESSED

TOP_PCT = 0.85        # top 15% of projected points within position
TEMPLATE_OWN = 15.0   # % owned
GEM_OWN = 5.0
TRAP_LUCK = 1.0       # goals+assists above xGI over the last 3 GWs
TRAP_MAX_PCT = 0.95   # traps can't be in the model's top 5% for their position


def build(proj: pd.DataFrame, gw: pd.DataFrame, events, total_managers: float) -> pd.DataFrame:
    agg = (proj.groupby(["element", "web_name", "position", "team", "price", "selected_by_percent",
                         "chance_of_playing_next_round", "news", "transfers_in_event", "transfers_out_event",
                         f"mins_r5", "xgi90_r"], dropna=False)
               .agg(proj_pts=("pred_adj", "sum"), fixtures=("event", "size")).reset_index())
    latest = gw.sort_values("GW").groupby("element").tail(1)[["element", f"luck_last{W}", f"ga_last{W}", f"xgi_last{W}", f"pts_last{W}"]]
    df = agg.merge(latest, on="element", how="left")
    df["own_pct"] = pd.to_numeric(df["selected_by_percent"], errors="coerce")
    df["net_buy_pct"] = (df["transfers_in_event"] - df["transfers_out_event"]) / total_managers * 100
    df["proj_pct_rank"] = df.groupby("position")["proj_pts"].rank(pct=True)
    buy_cut = df["net_buy_pct"].quantile(0.97)

    elite = df["proj_pct_rank"] >= TOP_PCT
    nailed = df["mins_r5"].fillna(0) >= 60
    available = df["chance_of_playing_next_round"].fillna(100) >= 75
    # order matters: a heavily-bought, over-performing player is flagged as a trap first
    trap = (df.net_buy_pct >= buy_cut) & (df.net_buy_pct > 0) & (df[f"luck_last{W}"] >= TRAP_LUCK) & (df.proj_pct_rank < TRAP_MAX_PCT)
    df["label"] = np.select(
        [trap,
         elite & available & (df.own_pct >= TEMPLATE_OWN),
         elite & available & nailed & (df.own_pct < GEM_OWN)],
        ["Crowd trap", "Template pick", "Hidden gem"], default="")
    df["reason"] = df.apply(_reason, axis=1)
    df = df.sort_values("proj_pts", ascending=False)
    cols = ["web_name", "team_name", "position", "price", "own_pct", "net_buy_pct", "proj_pts", "fixtures",
            "label", "reason", f"pts_last{W}", f"ga_last{W}", f"xgi_last{W}", f"luck_last{W}", "mins_r5", "xgi90_r",
            "chance_of_playing_next_round", "news", "element"]
    df.attrs["events"] = [int(e) for e in events]
    return df, cols


def _reason(r):
    bits = [f"{r.proj_pts:.1f} projected pts over {int(r.fixtures)} fixture(s)",
            f"top {max(1, round((1 - r.proj_pct_rank) * 100))}% of {r.position}s"]
    if r.label == "Hidden gem":
        bits.append(f"only {r.own_pct:.1f}% owned")
    if r.label == "Template pick":
        bits.append(f"{r.own_pct:.0f}% owned — not having him is the risk")
    if r.label == "Crowd trap":
        bits.append(f"{r[f'ga_last{W}']:.0f} G+A from {r[f'xgi_last{W}']:.1f} xGI in last {W} GWs — likely to cool off")
    if pd.notna(r.chance_of_playing_next_round) and r.chance_of_playing_next_round < 100:
        bits.append(f"⚠ {int(r.chance_of_playing_next_round)}% chance of playing")
    return "; ".join(bits)


def save(df, cols, teams):
    df = df.assign(team_name=df["team"].map(dict(zip(teams.id, teams.short_name))),
                   team_full=df["team"].map(dict(zip(teams.id, teams.name))))
    cols = cols + ["team_full"]
    df[cols].to_csv(PROCESSED / "picks.csv", index=False)
    pd.Series({"events": df.attrs.get("events", [])}).to_json(PROCESSED / "picks_meta.json")
    return df[cols]

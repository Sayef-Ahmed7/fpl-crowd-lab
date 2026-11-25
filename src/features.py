"""Feature engineering.

fixture_table(): one row per player per fixture, with features built only from
                 matches *before* that fixture (no leakage) -> model training.
gameweek_table(): one row per player per gameweek, with crowd behaviour
                 (ownership, net transfers) -> crowd research.
"""
import numpy as np
import pandas as pd

from .config import CROWD_WINDOW, FUTURE_WINDOW, POSITIONS, ROLL

NUM = ["total_points", "minutes", "goals_scored", "assists", "expected_goals", "expected_assists",
       "expected_goal_involvements", "expected_goals_conceded", "bps", "bonus", "starts", "saves",
       "clean_sheets", "value", "selected", "transfers_balance", "transfers_in", "transfers_out"]

PLAYER_ROLL = {  # output name -> source column
    "pts": "total_points", "mins": "minutes", "xg": "expected_goals", "xa": "expected_assists",
    "xgi": "expected_goal_involvements", "ga": "ga", "bps": "bps", "starts": "starts",
    "saves": "saves", "cs": "clean_sheets", "xgc": "expected_goals_conceded",
}

MODEL_FEATURES = (
    ["pos_code", "was_home", "price"]
    + [f"{k}_r{ROLL}" for k in PLAYER_ROLL]
    + ["xgi90_r", "xg90_r", "pts_per_app_season", "apps_season", "mins_season",
       "team_xg_r", "team_xga_r", "opp_xg_r", "opp_xga_r"]
)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw["position"].isin(POSITIONS)].copy()
    for c in NUM:
        d[c] = pd.to_numeric(d.get(c), errors="coerce")
    d["kickoff"] = pd.to_datetime(d["kickoff_time"], utc=True)
    d["was_home"] = d["was_home"].astype(str).str.lower().eq("true").astype(int)
    d["ga"] = d["goals_scored"] + d["assists"]
    d["price"] = d["value"] / 10
    d["pos_code"] = d["position"].map({p: i for i, p in enumerate(POSITIONS)})
    d["player_key"] = d["season"] + "_" + d["element"].astype(str)
    # a player's own team id = the other team in the fixture (robust to mid-season transfers)
    pair = d.groupby(["season", "fixture"])["opponent_team"].agg(lambda s: tuple(sorted(s.unique())))
    d = d.join(pair.rename("pair"), on=["season", "fixture"])
    d["team_id"] = [a[0] if a[1] == o else a[1] if len(a) == 2 else np.nan
                    for a, o in zip(d["pair"], d["opponent_team"])]
    return d.drop(columns="pair")


def team_form(d: pd.DataFrame) -> pd.DataFrame:
    """Team attacking/defensive xG form. `pre` columns exclude the match itself; `post` include it."""
    tm = (d.groupby(["season", "fixture", "team_id"])
            .agg(xg=("expected_goals", "sum"), kickoff=("kickoff", "first"), opp=("opponent_team", "first"))
            .reset_index())
    opp = tm[["season", "fixture", "team_id", "xg"]].rename(columns={"team_id": "opp", "xg": "xga"})
    tm = tm.merge(opp, on=["season", "fixture", "opp"]).sort_values(["season", "team_id", "kickoff"])
    g = tm.groupby(["season", "team_id"])
    for c in ("xg", "xga"):
        tm[f"{c}_post"] = g[c].transform(lambda s: s.rolling(ROLL, min_periods=1).mean())
        tm[f"{c}_pre"] = g[f"{c}_post"].shift(1)
    return tm


def add_player_rolling(d: pd.DataFrame, shift: bool = True) -> pd.DataFrame:
    d = d.sort_values(["player_key", "kickoff"]).copy()
    g = d.groupby("player_key")
    sh = (lambda s: s.shift(1)) if shift else (lambda s: s)
    for name, col in PLAYER_ROLL.items():
        d[f"{name}_r{ROLL}"] = g[col].transform(lambda s: sh(s).rolling(ROLL, min_periods=1).mean())
    mins_sum = g["minutes"].transform(lambda s: sh(s).rolling(ROLL, min_periods=1).sum())
    for k in ("expected_goal_involvements", "expected_goals"):
        tot = g[k].transform(lambda s: sh(s).rolling(ROLL, min_periods=1).sum())
        d[{"expected_goal_involvements": "xgi90_r", "expected_goals": "xg90_r"}[k]] = np.where(mins_sum >= 90, tot / mins_sum * 90, np.nan)
    played = (d["minutes"] > 0).astype(int)
    d["_played"] = played
    d["apps_season"] = g["_played"].transform(lambda s: sh(s).cumsum())
    d["mins_season"] = g["minutes"].transform(lambda s: sh(s).cumsum())
    pts_cum = g["total_points"].transform(lambda s: sh(s).cumsum())
    d["pts_per_app_season"] = np.where(d["apps_season"] > 0, pts_cum / d["apps_season"], np.nan)
    return d.drop(columns="_played")


def fixture_table(raw: pd.DataFrame):
    d = clean(raw)
    tm = team_form(d)
    d = add_player_rolling(d, shift=True)
    pre = tm[["season", "fixture", "team_id", "xg_pre", "xga_pre"]]
    d = d.merge(pre.rename(columns={"xg_pre": "team_xg_r", "xga_pre": "team_xga_r"}), on=["season", "fixture", "team_id"], how="left")
    d = d.merge(pre.rename(columns={"team_id": "opponent_team", "xg_pre": "opp_xg_r", "xga_pre": "opp_xga_r"}),
                on=["season", "fixture", "opponent_team"], how="left")
    return d, tm


def gameweek_table(d: pd.DataFrame) -> pd.DataFrame:
    """Player-gameweek table for crowd research. Transfers in GW g happen before the g deadline,
    so they can only react to information up to GW g-1."""
    gw = (d.groupby(["season", "player_key", "element", "name", "position", "GW"])
            .agg(pts=("total_points", "sum"), mins=("minutes", "sum"), ga=("ga", "sum"),
                 xgi=("expected_goal_involvements", "sum"), selected=("selected", "first"),
                 net=("transfers_balance", "first"), price=("price", "first"), team_id=("team_id", "last"))
            .reset_index().sort_values(["player_key", "GW"]))
    # FPL squads have 15 players, so sum(selected)/15 ~= number of active managers
    managers = gw.groupby(["season", "GW"])["selected"].transform("sum") / 15
    gw["own_pct"] = gw["selected"] / managers * 100
    gw["net_buy_pct"] = gw["net"] / managers * 100

    g = gw.groupby("player_key")
    w = CROWD_WINDOW
    for c in ("pts", "mins", "ga", "xgi"):
        gw[f"{c}_prev{w}"] = g[c].transform(lambda s: s.shift(1).rolling(w, min_periods=w).sum())
        gw[f"{c}_last{w}"] = g[c].transform(lambda s: s.rolling(w, min_periods=1).sum())  # incl. current GW
    gw[f"luck_prev{w}"] = gw[f"ga_prev{w}"] - gw[f"xgi_prev{w}"]
    gw[f"luck_last{w}"] = gw[f"ga_last{w}"] - gw[f"xgi_last{w}"]
    gw["own_prev"] = g["own_pct"].shift(1)
    f = FUTURE_WINDOW
    gw[f"pts_next{f}"] = g["pts"].transform(lambda s: s[::-1].rolling(f, min_periods=f).sum()[::-1])
    return gw

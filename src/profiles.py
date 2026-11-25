"""Player-profile tables for the dashboard (data/raw is not committed, so everything the app needs goes to processed).

  players.parquet      one row per current player: bio, photo code, team names, season totals, ICT, form, price
  player_gws.parquet   current-season match log: opponent, minutes, points, goals, xG, threat, ...
  projections.parquet  model projection per upcoming fixture, with opponent and fixture difficulty
"""
import pandas as pd

from .config import PROCESSED

PLAYER_COLS = [
    "id", "code", "first_name", "second_name", "web_name", "team", "element_type", "now_cost", "status",
    "chance_of_playing_next_round", "news", "birth_date", "selected_by_percent", "form", "points_per_game",
    "total_points", "event_points", "minutes", "starts", "goals_scored", "assists", "clean_sheets",
    "goals_conceded", "saves", "bonus", "bps", "yellow_cards", "red_cards", "defensive_contribution",
    "influence", "creativity", "threat", "ict_index", "ict_index_rank", "ict_index_rank_type",
    "threat_rank_type", "creativity_rank_type", "influence_rank_type", "form_rank_type",
    "expected_goals", "expected_assists", "expected_goal_involvements", "expected_goals_conceded",
    "expected_goals_per_90", "expected_assists_per_90", "expected_goal_involvements_per_90",
    "transfers_in_event", "transfers_out_event", "cost_change_start", "ep_next", "penalties_order",
    "value_season", "dreamteam_count",
]
GW_COLS = [
    "element", "GW", "kickoff_time", "opponent_team", "was_home", "team_h_score", "team_a_score", "minutes",
    "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded", "saves", "bonus", "bps",
    "expected_goals", "expected_assists", "expected_goal_involvements", "influence", "creativity", "threat",
    "ict_index", "defensive_contribution", "value", "selected", "transfers_balance",
]


def save(players: pd.DataFrame, teams: pd.DataFrame, merged_current: pd.DataFrame,
         fixtures: pd.DataFrame, proj: pd.DataFrame):
    short = dict(zip(teams.id, teams.short_name))
    full = dict(zip(teams.id, teams.name))

    p = players[[c for c in PLAYER_COLS if c in players]].copy()
    p["team_name"], p["team_full"] = p.team.map(short), p.team.map(full)
    p["price"] = p.now_cost / 10
    p.to_parquet(PROCESSED / "players.parquet", index=False)

    g = merged_current[[c for c in GW_COLS if c in merged_current]].copy()
    g["opponent"] = g.opponent_team.map(short)
    g.sort_values(["element", "GW", "kickoff_time"]).to_parquet(PROCESSED / "player_gws.parquet", index=False)

    pr = proj[["element", "event", "team_id", "opponent_team", "was_home", "pred", "pred_adj"]].copy()
    pr["opponent"] = pr.opponent_team.map(short)
    if {"team_h_difficulty", "team_a_difficulty"} <= set(fixtures.columns):
        # fixture difficulty from the player's side, and kickoff time, matched on (event, home, away)
        f = fixtures[["event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty", "kickoff_time"]]
        home = pr[pr.was_home == 1].merge(f, left_on=["event", "team_id", "opponent_team"],
                                          right_on=["event", "team_h", "team_a"], how="left")
        home["difficulty"] = home.team_h_difficulty
        away = pr[pr.was_home == 0].merge(f, left_on=["event", "opponent_team", "team_id"],
                                          right_on=["event", "team_h", "team_a"], how="left")
        away["difficulty"] = away.team_a_difficulty
        pr = pd.concat([home, away])[list(pr.columns) + ["difficulty", "kickoff_time"]]
    pr.sort_values(["element", "event"]).to_parquet(PROCESSED / "projections.parquet", index=False)

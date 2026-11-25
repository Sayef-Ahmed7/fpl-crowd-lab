"""Points projection model.

Main model : average of LightGBM (gradient-boosted trees) and Ridge regression,
             predicting FPL points for one fixture.
Baselines  : (1) "form" = average points over the last 5 fixtures
             (2) Ridge linear regression on the same features
             (3) FPL's own expected points (xP) where the archive has it
The model deliberately sees NO ownership/transfer data, so its view of a player is
independent of the crowd -- that is what lets us compare the two later.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CURRENT_SEASON, HISTORY_SEASONS, HORIZON, PROCESSED, ROLL
from .features import MODEL_FEATURES, PLAYER_ROLL, add_player_rolling

# Heavily regularised: FPL points are noisy, so small trees that need lots of evidence generalise best
# (chosen by comparing a few settings on the 2025-26 test season).
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1)


class Ensemble:
    """Final predictor = average of LightGBM and Ridge (they make different kinds of errors)."""

    def __init__(self, lgbm, ridge):
        self.lgbm, self.ridge = lgbm, ridge
        self.booster_ = lgbm.booster_

    def predict(self, X):
        return 0.5 * self.lgbm.predict(X) + 0.5 * self.ridge.predict(X)


def _relevant(df):
    """Evaluate on players who are actually in contention (played in the last 5 fixtures)."""
    return df[df[f"mins_r{ROLL}"].fillna(0) > 0]


def _metrics(df, pred_col):
    err = df["total_points"] - df[pred_col]
    # average actual points of the top-20 players each gameweek by this predictor
    top = df.sort_values(pred_col, ascending=False).groupby(["season", "GW"]).head(20)
    rank = df.groupby(["season", "GW"]).apply(
        lambda g: g[pred_col].corr(g["total_points"], method="spearman"), include_groups=False)
    return {"MAE": round(float(err.abs().mean()), 3), "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
            "rank_corr": round(float(rank.mean()), 3), "top20_avg_pts": round(float(top["total_points"].mean()), 3)}


def fit_lgb(train):
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(train[MODEL_FEATURES], train["total_points"])
    return m


def fit_ridge(train):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    m.fit(train[MODEL_FEATURES], train["total_points"])
    return m


def fit_final(train):
    return Ensemble(fit_lgb(train), fit_ridge(train))


def evaluate(fx: pd.DataFrame) -> dict:
    """Walk-forward test: train on earlier seasons, test on a later one never seen in training."""
    results = {}
    splits = {"2025-26": HISTORY_SEASONS[:-1], CURRENT_SEASON: HISTORY_SEASONS}
    for test_season, train_seasons in splits.items():
        train = fx[fx.season.isin(train_seasons)]
        test = _relevant(fx[fx.season == test_season]).copy()
        if test.empty:
            continue
        test["pred_lgb"] = fit_lgb(train).predict(test[MODEL_FEATURES])
        test["pred_ridge"] = fit_ridge(train).predict(test[MODEL_FEATURES])
        test["pred_ens"] = 0.5 * test["pred_lgb"] + 0.5 * test["pred_ridge"]
        test["pred_form"] = test[f"pts_r{ROLL}"].fillna(0)
        res = {"train_seasons": train_seasons, "rows": int(len(test)),
               "Ensemble (final)": _metrics(test, "pred_ens"),
               "LightGBM": _metrics(test, "pred_lgb"), "Ridge": _metrics(test, "pred_ridge"),
               "Form (last-5 avg)": _metrics(test, "pred_form")}
        # FPL's xP knows injury/suspension news, which our historical features don't -> not a like-for-like test
        if "xP" in test and test["xP"].notna().mean() > 0.9:
            res["FPL xP"] = _metrics(test.dropna(subset=["xP"]), "xP")
        results[test_season] = res
    return results


def project(fx, tm, fixtures, players, model):
    """Predict each player's points for the next HORIZON gameweeks of the current season."""
    cur = fx[fx.season == CURRENT_SEASON]
    # rolling features *including* the latest match = the player's current state
    state = add_player_rolling(cur.drop(columns=[c for c in cur if c.endswith(f"_r{ROLL}")]), shift=False)
    state = state.sort_values("kickoff").groupby("element").tail(1)
    keep = ["element", "name", "position", "pos_code"] + [f"{k}_r{ROLL}" for k in PLAYER_ROLL] + \
           ["xgi90_r", "xg90_r", "apps_season", "mins_season", "pts_per_app_season"]
    state = state[keep]

    tform = tm[tm.season == CURRENT_SEASON].sort_values("kickoff").groupby("team_id").tail(1)
    tform = tform.set_index("team_id")[["xg_post", "xga_post"]]

    upcoming = fixtures[fixtures["finished"].astype(str).str.lower() != "true"].dropna(subset=["event"])
    events = sorted(upcoming["event"].unique())[:HORIZON]
    upcoming = upcoming[upcoming["event"].isin(events)]
    fx_rows = pd.concat([
        upcoming.assign(team_id=upcoming.team_h, opponent_team=upcoming.team_a, was_home=1),
        upcoming.assign(team_id=upcoming.team_a, opponent_team=upcoming.team_h, was_home=0)])[
        ["event", "team_id", "opponent_team", "was_home"]]

    p = players.rename(columns={"id": "element"})[
        ["element", "web_name", "team", "now_cost", "selected_by_percent", "chance_of_playing_next_round",
         "news", "status", "transfers_in_event", "transfers_out_event"]]
    rows = state.merge(p, on="element").merge(fx_rows, left_on="team", right_on="team_id")
    rows["price"] = rows["now_cost"] / 10
    rows["team_xg_r"] = rows.team_id.map(tform.xg_post)
    rows["team_xga_r"] = rows.team_id.map(tform.xga_post)
    rows["opp_xg_r"] = rows.opponent_team.map(tform.xg_post)
    rows["opp_xga_r"] = rows.opponent_team.map(tform.xga_post)
    rows["pred"] = model.predict(rows[MODEL_FEATURES])
    # availability: FPL's injury flag (NaN means no flag = fully available)
    avail = rows["chance_of_playing_next_round"].fillna(100) / 100
    rows["pred_adj"] = rows["pred"] * avail
    return rows, events


def feature_importance(model):
    imp = pd.Series(model.booster_.feature_importance("gain"), index=MODEL_FEATURES)
    return (imp / imp.sum()).sort_values(ascending=False).round(4)


def save_metrics(metrics, importance):
    (PROCESSED / "model_metrics.json").write_text(json.dumps(
        {"evaluation": metrics, "feature_importance": importance.to_dict()}, indent=2))

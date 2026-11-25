"""Research question: does the FPL crowd chase noise?

Q1  What drives transfers?  OLS:  net buys ~ underlying xGI + luck + price + position + ownership
Q2  What predicts the future? OLS: next-4-GW points ~ the same variables
    If luck matters a lot in Q1 but little in Q2, the crowd is reacting to noise.
Q3  Practical test: each GW, take the 10 most-bought players and split them into
    "lucky" (returns above their xGI) vs "earned"; compare what they score next.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .config import CROWD_WINDOW as W, FUTURE_WINDOW as F, PROCESSED


def _sample(gw):
    s = gw.dropna(subset=[f"pts_prev{W}", f"luck_prev{W}", f"pts_next{F}", "own_prev", "net_buy_pct"])
    s = s[(s[f"mins_prev{W}"] >= 90) & (s.position != "GK")].copy()   # players actually in contention
    for c in (f"xgi_prev{W}", f"luck_prev{W}", "price", "own_prev"):
        s[f"z_{c}"] = (s[c] - s[c].mean()) / s[c].std()
    return s


def run(gw: pd.DataFrame) -> dict:
    s = _sample(gw)
    rhs = f"z_xgi_prev{W} + z_luck_prev{W} + z_price + z_own_prev + C(position)"
    q1 = smf.ols(f"net_buy_pct ~ {rhs}", data=s).fit(cov_type="cluster", cov_kwds={"groups": s.player_key.astype("category").cat.codes})
    q2 = smf.ols(f"pts_next{F} ~ {rhs}", data=s).fit(cov_type="cluster", cov_kwds={"groups": s.player_key.astype("category").cat.codes})

    def coefs(m, scale=1.0):
        out = {}
        for k, label in ((f"z_xgi_prev{W}", "underlying_xgi"), (f"z_luck_prev{W}", "luck"),
                         ("z_price", "price"), ("z_own_prev", "ownership")):
            out[label] = {"coef": round(float(m.params[k] * scale), 4), "p": float(m.pvalues[k])}
        return out

    # Q3: most-bought players per GW, lucky vs earned
    top = s.sort_values("net_buy_pct", ascending=False).groupby(["season", "GW"]).head(10)
    top = top.assign(group=np.where(top[f"luck_prev{W}"] > 0.5, "lucky (returns > xGI)", "earned (returns ≈/below xGI)"))
    # comparison group: low-owned players with top-10 underlying xGI that GW
    gems = s[s.own_prev < 5].sort_values(f"xgi_prev{W}", ascending=False).groupby(["season", "GW"]).head(10)
    q3 = top.groupby("group").agg(n=(f"pts_next{F}", "size"), avg_next4=(f"pts_next{F}", "mean"),
                                   avg_prev3=(f"pts_prev{W}", "mean"), avg_luck=(f"luck_prev{W}", "mean"))
    q3.loc["low-owned, high xGI (<5% owned)"] = [len(gems), gems[f"pts_next{F}"].mean(),
                                                 gems[f"pts_prev{W}"].mean(), gems[f"luck_prev{W}"].mean()]
    q3 = q3.round(2).reset_index()

    persist = float(s[f"luck_prev{W}"].corr(s[f"pts_next{F}"]))
    res = {
        "sample_rows": int(len(s)), "seasons": sorted(s.season.unique().tolist()),
        "q1_transfers": {"r2": round(q1.rsquared, 3), "coefs_per_1sd": coefs(q1)},
        "q2_future_points": {"r2": round(q2.rsquared, 3), "coefs_per_1sd": coefs(q2)},
        "q3_top_buys": q3.to_dict(orient="records"),
        "corr_luck_future_pts": round(persist, 3),
    }
    # headline: share of crowd's reaction explained by luck vs underlying, compared with what predicts the future
    l1, x1 = res["q1_transfers"]["coefs_per_1sd"]["luck"]["coef"], res["q1_transfers"]["coefs_per_1sd"]["underlying_xgi"]["coef"]
    l2, x2 = res["q2_future_points"]["coefs_per_1sd"]["luck"]["coef"], res["q2_future_points"]["coefs_per_1sd"]["underlying_xgi"]["coef"]
    res["headline"] = {"crowd_luck_to_xgi_ratio": round(l1 / x1, 2) if x1 else None,
                       "future_luck_to_xgi_ratio": round(l2 / x2, 2) if x2 else None}
    (PROCESSED / "research.json").write_text(json.dumps(res, indent=2, default=float))
    return res

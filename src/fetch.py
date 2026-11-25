"""Data loading.

Two sources, same output schema (data/raw/*.csv):
  * archive -- community archive on GitHub (past seasons + current season, updated regularly)
  * live    -- the official FPL API, for the current season (run this weekly)
"""
import time

import pandas as pd
import requests

from .config import ALL_SEASONS, ARCHIVE_URL, CURRENT_SEASON, FPL_API, RAW

HEADERS = {"User-Agent": "fpl-crowd-lab (student project)"}


def _download(url: str, dest, force: bool = False):
    if dest.exists() and not force:
        return
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)


def download_archive(force_current: bool = True):
    """Gameweek-by-gameweek history for every season, plus fixtures/teams/player snapshot for the current one."""
    for season in ALL_SEASONS:
        force = force_current and season == CURRENT_SEASON
        _download(ARCHIVE_URL.format(season=season, file="gws/merged_gw.csv"), RAW / f"merged_{season}.csv", force)
    for f in ("fixtures", "teams", "players_raw"):
        _download(ARCHIVE_URL.format(season=CURRENT_SEASON, file=f"{f}.csv"), RAW / f"{f}_{CURRENT_SEASON}.csv", force_current)


def fetch_live(pause: float = 0.15):
    """Rebuild the current season's files straight from the official FPL API (~700 requests, ~2 min)."""
    s = requests.Session()
    s.headers.update(HEADERS)
    boot = s.get(FPL_API + "bootstrap-static/", timeout=60).json()
    fixtures = pd.DataFrame(s.get(FPL_API + "fixtures/", timeout=60).json())

    teams = pd.DataFrame(boot["teams"])
    players = pd.DataFrame(boot["elements"])
    pos = {t["id"]: t["singular_name_short"] for t in boot["element_types"]}
    pos = {k: ("GK" if v in ("GKP", "GK") else v) for k, v in pos.items()}
    team_name = dict(zip(teams.id, teams.name))

    rows = []
    for _, p in players.iterrows():
        hist = s.get(FPL_API + f"element-summary/{p.id}/", timeout=60).json().get("history", [])
        for h in hist:
            h.update(name=f"{p.first_name} {p.second_name}", position=pos.get(p.element_type),
                     team=team_name.get(p.team), GW=h["round"])
            rows.append(h)
        time.sleep(pause)

    pd.DataFrame(rows).to_csv(RAW / f"merged_{CURRENT_SEASON}.csv", index=False)
    fixtures.drop(columns=["stats"], errors="ignore").to_csv(RAW / f"fixtures_{CURRENT_SEASON}.csv", index=False)
    teams.to_csv(RAW / f"teams_{CURRENT_SEASON}.csv", index=False)
    players.to_csv(RAW / f"players_raw_{CURRENT_SEASON}.csv", index=False)
    # bootstrap knows the real number of managers -- keep it for ownership maths
    pd.Series({"total_players": boot.get("total_players")}).to_json(RAW / "meta.json")


def load_merged() -> pd.DataFrame:
    frames = []
    for season in ALL_SEASONS:
        path = RAW / f"merged_{season}.csv"
        try:
            d = pd.read_csv(path)
        except UnicodeDecodeError:
            d = pd.read_csv(path, encoding="latin-1")
        d["season"] = season
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load_current_meta():
    fixtures = pd.read_csv(RAW / f"fixtures_{CURRENT_SEASON}.csv")
    teams = pd.read_csv(RAW / f"teams_{CURRENT_SEASON}.csv")
    players = pd.read_csv(RAW / f"players_raw_{CURRENT_SEASON}.csv")
    return fixtures, teams, players

"""Project-wide settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Past seasons used for training / research, plus the live season.
HISTORY_SEASONS = ["2023-24", "2024-25", "2025-26"]
CURRENT_SEASON = "2026-27"
ALL_SEASONS = HISTORY_SEASONS + [CURRENT_SEASON]

# Community archive of FPL data (github.com/vaastav/Fantasy-Premier-League)
ARCHIVE_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/{file}"
FPL_API = "https://fantasy.premierleague.com/api/"

POSITIONS = ["GK", "DEF", "MID", "FWD"]
ROLL = 5            # fixtures in the rolling form window (model features)
CROWD_WINDOW = 3    # gameweeks of "recent form" the crowd reacts to
FUTURE_WINDOW = 4   # gameweeks of future points used to judge crowd decisions
HORIZON = 3         # gameweeks ahead the pick engine projects

for p in (RAW, PROCESSED):
    p.mkdir(parents=True, exist_ok=True)

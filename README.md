# ⚽ FPL Crowd Lab

Does the Fantasy Premier League crowd chase noise? This project measures how millions of FPL managers react to lucky streaks, then uses that finding to suggest picks:

- **Template picks**: widely owned *and* rated highly by the model
- **Hidden gems**: rated highly, owned by under 5% of managers, nailed-on minutes
- **Crowd traps**: heavily bought, but their recent returns ran well above their xGI

## Quick start

```bash
pip install -r requirements.txt
python -m src.pipeline                 # community archive data (fast, no API calls)
python -m src.pipeline --source live   # current season straight from the official FPL API (~2 min)
streamlit run app.py
```

## How it works

| Step | File | What it does |
|---|---|---|
| 1 | `src/fetch.py` | Downloads 2023-24 → 2026-27 gameweek data (archive) or pulls the live FPL API |
| 2 | `src/features.py` | Rolling 5-fixture form, xG/xGI per 90, team and opponent xG form, luck, ownership % |
| 3 | `src/model.py` | LightGBM + Ridge ensemble predicting points per fixture; walk-forward tested against a "form" baseline |
| 4 | `src/research.py` | Regressions: what drives transfers vs what predicts future points |
| 5 | `src/picks.py` | Combines projections with ownership and transfer data to label players |
| 6 | `src/profiles.py` | Saves player bios, match logs and per-fixture projections for the profile pages |
| 7 | `app.py` | Streamlit dashboard (click any player for a full profile; `?player=<id>` links straight to one) |

The model never sees ownership or transfer data, so its view of a player is independent of the crowd.

## Data
- [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League): community archive of past seasons
- Official FPL API (`fantasy.premierleague.com/api/`): undocumented and public, so keep requests polite

`.github/workflows/update.yml` refreshes the picks every Tuesday and Friday.

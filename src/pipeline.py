"""Run everything:  python -m src.pipeline [--source archive|live] [--skip-download]"""
import argparse
import json

from . import features, fetch, model, picks, profiles, research
from .config import CURRENT_SEASON, PROCESSED, RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["archive", "live"], default="archive")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()

    if not a.skip_download:
        print("1/6 downloading data ...")
        fetch.download_archive(force_current=(a.source == "archive"))
        if a.source == "live":
            fetch.fetch_live()

    print("2/6 building features ...")
    fx, tm = features.fixture_table(fetch.load_merged())
    gw = features.gameweek_table(fx)
    gw.to_parquet(PROCESSED / "gameweeks.parquet")

    print("3/6 walk-forward evaluation ...")
    metrics = model.evaluate(fx)
    for season, r in metrics.items():
        print(f"   test {season}:", {k: v for k, v in r.items() if isinstance(v, dict)})

    print("4/6 crowd research ...")
    res = research.run(gw)
    print("   headline:", res["headline"])

    print("5/6 training final model + projecting ...")
    final = model.fit_final(fx)               # all seasons incl. played GWs of the current one
    model.save_metrics(metrics, model.feature_importance(final))
    fixtures, teams, players = fetch.load_current_meta()
    proj, events = model.project(fx, tm, fixtures, players, final)

    print("6/6 labelling picks ...")
    total = gw[gw.season == CURRENT_SEASON].groupby("GW")["selected"].sum().iloc[-1] / 15
    meta = RAW / "meta.json"
    if a.source == "live" and meta.exists():
        total = json.loads(meta.read_text()).get("total_players") or total
    df, cols = picks.build(proj, gw[gw.season == CURRENT_SEASON], events, total)
    out = picks.save(df, cols, teams)
    merged = fetch.load_merged()
    profiles.save(players, teams, merged[merged.season == CURRENT_SEASON], fixtures, proj)
    print(out[out.label != ""].groupby("label").head(3)[["web_name", "position", "price", "own_pct", "proj_pts", "label"]])
    print(f"done -> {PROCESSED}")


if __name__ == "__main__":
    main()

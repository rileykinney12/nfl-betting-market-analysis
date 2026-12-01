"""
Project 3: Build your own NFL player-prop line history.

Each run saves a snapshot of current NFL player-prop lines (passing, rushing,
receiving yards and anytime TD) from The Odds API into data/nfl_props_log.csv.
Run it once a week, a few hours before kickoff, and after a season you will
have real prop lines to test against results -- data most people don't have.

Setup (one time):
  1. Get a free API key at https://the-odds-api.com (500 credits per month).
  2. In Terminal, before running:  export ODDS_API_KEY="your_key_here"
     (or put the key alone in a file named odds_api_key.txt in this folder)

Run:
  python log_nfl_props.py              # games starting in the next 36 hours
  python log_nfl_props.py --hours 72   # widen the window
  python log_nfl_props.py --dry-run    # list the games and estimated cost, pull nothing

Cost on the free plan: about 4 credits per game (4 markets x 1 region).
A full Sunday slate is roughly 50-60 credits, so one run per week fits easily.
"""

import argparse
import csv
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
MARKETS = ["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_anytime_td"]
REGIONS = "us"
MIN_CREDITS_LEFT = 25  # stop before draining the monthly quota

HERE = Path(__file__).parent
LOG = HERE / "data" / "nfl_props_log.csv"
FIELDS = ["snapshot_utc", "event_id", "commence_utc", "home_team", "away_team",
          "bookmaker", "book_last_update", "market", "player", "side", "line", "price"]


def get_api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    keyfile = HERE / "odds_api_key.txt"
    if not key and keyfile.exists():
        key = keyfile.read_text().strip()
    if not key:
        sys.exit("No API key found. Run:  export ODDS_API_KEY=\"your_key\"  (or create odds_api_key.txt)")
    return key


def call(path: str, params: dict):
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            remaining = resp.headers.get("x-requests-remaining")
            return json.loads(resp.read()), remaining
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")[:300]
        sys.exit(f"API error {e.code}: {body}")


def flatten(event: dict, odds: dict, snapshot: str):
    for book in odds.get("bookmakers", []):
        for market in book.get("markets", []):
            for o in market.get("outcomes", []):
                yield {
                    "snapshot_utc": snapshot,
                    "event_id": event["id"],
                    "commence_utc": event["commence_time"],
                    "home_team": event["home_team"],
                    "away_team": event["away_team"],
                    "bookmaker": book.get("key"),
                    "book_last_update": market.get("last_update", book.get("last_update")),
                    "market": market.get("key"),
                    "player": o.get("description"),
                    "side": o.get("name"),          # Over / Under / Yes
                    "line": o.get("point"),         # blank for anytime TD
                    "price": o.get("price"),        # American odds
                }


def append_rows(rows):
    LOG.parent.mkdir(exist_ok=True)
    new_file = not LOG.exists()
    with LOG.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=36, help="only games starting within this many hours")
    ap.add_argument("--dry-run", action="store_true", help="list games and estimated cost without pulling odds")
    args = ap.parse_args()

    key = get_api_key()
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=args.hours)

    # The events list is free (does not use credits)
    events, _ = call(f"/sports/{SPORT}/events", {"apiKey": key, "dateFormat": "iso"})
    upcoming = [e for e in events
                if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= cutoff]

    est = len(upcoming) * len(MARKETS)
    print(f"{len(upcoming)} games start in the next {args.hours:g} hours (about {est} credits).")
    for e in upcoming:
        print(f"  {e['commence_time']}  {e['away_team']} @ {e['home_team']}")
    if args.dry_run or not upcoming:
        return

    snapshot = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    total, remaining = 0, None
    for e in upcoming:
        if remaining is not None and int(float(remaining)) < MIN_CREDITS_LEFT:
            print(f"Stopping: only {remaining} credits left this month.")
            break
        odds, remaining = call(f"/sports/{SPORT}/events/{e['id']}/odds", {
            "apiKey": key, "regions": REGIONS, "markets": ",".join(MARKETS),
            "oddsFormat": "american", "dateFormat": "iso"})
        rows = list(flatten(e, odds, snapshot))
        append_rows(rows)
        total += len(rows)
        print(f"  saved {len(rows):>4} lines  {e['away_team']} @ {e['home_team']}")

    print(f"\nDone: {total} prop lines added to {LOG}")
    if remaining is not None:
        print(f"Credits left this month: {remaining}")


if __name__ == "__main__":
    main()

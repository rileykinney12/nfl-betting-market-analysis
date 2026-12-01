"""
Project 4: Prop finder -- real lines (main + alternate) scored against real hit rates.

For every NFL player prop line posted for upcoming games, this script:
  1. Pulls the line and price from every US book on The Odds API (main AND alt lines).
  2. Pulls each player's game logs from nflverse (this season + last season).
  3. Computes how often the player would have cleared THAT exact line:
     last 5 games, last 10 games, this season, last season.
  4. Converts the book's price to an implied probability, finds the best price
     across books, and estimates a "fair" probability for the line.
  5. Ranks lines by estimated edge and saves everything to a CSV.

How the fair probability is estimated (read this before betting anything):
  Small samples lie. A player who went over 60.5 yards in 4 of his last 5 games
  has a "80% hit rate" that means very little (your own analyze_player_props.py
  found WR receiving yards correlate only ~0.16 game to game). So the estimate
  starts from the market's own consensus probability (median across books, with
  the vig removed where both sides are posted) and only moves toward the
  player's hit rate in proportion to how many games back it up:

      est_prob = (n * hit_rate + K * market_prob) / (n + K)      K = 12 by default

  "edge" = est_prob - implied probability of the best available price.
  A positive edge says "the history disagrees with this price enough to look at
  it more closely", not "this bet wins".

Setup: same as log_nfl_props.py (odds_api_key.txt or ODDS_API_KEY).

Run:
  python prop_finder.py --dry-run                 # games + credit estimate, pulls nothing
  python prop_finder.py                           # all games in the next 36 hours
  python prop_finder.py --team "Denver Broncos"   # one game only (saves credits)
  python prop_finder.py --markets yards           # yardage only (main + alt)
  python prop_finder.py --from-log data/raw_odds_2026-12-06.json   # re-score a saved pull, 0 credits

Credit cost: about 1 credit per market per game. The default set is 9 markets,
so ~9 credits/game. A full Sunday slate is ~120 credits; the free plan is 500/month.
Use --team or --markets to stay inside the free tier.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
REGIONS = "us"
MIN_CREDITS_LEFT = 25
K_SHRINK = 12          # games of "market weight" when blending hit rate with market price
MIN_GAMES = 4          # skip players with fewer logged games than this

HERE = Path(__file__).parent
DATA = HERE / "data"

# market key (base, without _alternate) -> function(stats_df) returning the stat Series
STAT_FOR_MARKET = {
    "player_pass_yds":        lambda d: d["passing_yards"],
    "player_pass_tds":        lambda d: d["passing_tds"],
    "player_pass_attempts":   lambda d: d["attempts"],
    "player_pass_completions": lambda d: d["completions"],
    "player_rush_yds":        lambda d: d["rushing_yards"],
    "player_rush_attempts":   lambda d: d["carries"],
    "player_reception_yds":   lambda d: d["receiving_yards"],
    "player_receptions":      lambda d: d["receptions"],
    "player_rush_reception_yds": lambda d: d["rushing_yards"] + d["receiving_yards"],
    "player_anytime_td":      lambda d: d["rushing_tds"] + d["receiving_tds"],   # "Yes" = at least 1
}

MARKET_SETS = {
    "default": ["player_pass_yds", "player_pass_yds_alternate",
                "player_rush_yds", "player_rush_yds_alternate",
                "player_reception_yds", "player_reception_yds_alternate",
                "player_receptions", "player_receptions_alternate",
                "player_anytime_td"],
    "yards":   ["player_pass_yds", "player_pass_yds_alternate",
                "player_rush_yds", "player_rush_yds_alternate",
                "player_reception_yds", "player_reception_yds_alternate"],
    "main":    ["player_pass_yds", "player_rush_yds", "player_reception_yds",
                "player_receptions", "player_anytime_td"],
    "alts":    ["player_pass_yds_alternate", "player_rush_yds_alternate",
                "player_reception_yds_alternate", "player_receptions_alternate"],
}


# --------------------------------------------------------------------------- odds helpers
def american_to_prob(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds < 0, -odds / (-odds + 100), 100 / (odds + 100))


def prob_to_american(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)


def norm_name(s: str) -> str:
    s = s if isinstance(s, str) else ""
    s = s.lower().replace(".", "").replace("'", "").replace("’", "")
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


# --------------------------------------------------------------------------- API
def get_api_key() -> str:
    key = os.environ.get("ODDS_API_KEY", "").strip()
    keyfile = HERE / "odds_api_key.txt"
    if not key and keyfile.exists():
        key = keyfile.read_text().strip()
    if not key:
        sys.exit('No API key found. Run:  export ODDS_API_KEY="your_key"  (or create odds_api_key.txt)')
    return key


def call(path: str, params: dict):
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return json.loads(resp.read()), resp.headers.get("x-requests-remaining")
    except urllib.error.HTTPError as e:
        sys.exit(f"API error {e.code}: {e.read().decode(errors='ignore')[:300]}")


def pull_odds(args, markets):
    key = get_api_key()
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(hours=args.hours)
    events, _ = call(f"/sports/{SPORT}/events", {"apiKey": key, "dateFormat": "iso"})  # free
    games = [e for e in events
             if now < datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= cutoff]
    if args.team:
        t = args.team.lower()
        games = [e for e in games if t in e["home_team"].lower() or t in e["away_team"].lower()]

    print(f"{len(games)} game(s) in window, {len(markets)} markets each "
          f"(about {len(games) * len(markets)} credits).")
    for e in games:
        print(f"  {e['commence_time']}  {e['away_team']} @ {e['home_team']}")
    if args.dry_run or not games:
        return None

    pulled, remaining = [], None
    for e in games:
        if remaining is not None and int(float(remaining)) < MIN_CREDITS_LEFT:
            print(f"Stopping: only {remaining} credits left this month.")
            break
        odds, remaining = call(f"/sports/{SPORT}/events/{e['id']}/odds", {
            "apiKey": key, "regions": REGIONS, "markets": ",".join(markets),
            "oddsFormat": "american", "dateFormat": "iso"})
        pulled.append(odds)
        print(f"  pulled {e['away_team']} @ {e['home_team']}")
    if remaining is not None:
        print(f"Credits left this month: {remaining}")

    DATA.mkdir(exist_ok=True)
    raw_path = DATA / f"raw_odds_{now:%Y-%m-%d_%H%M}.json"
    raw_path.write_text(json.dumps(pulled))
    print(f"Raw odds saved to {raw_path} (re-score later with --from-log, no credits)")
    return pulled


def flatten(events) -> pd.DataFrame:
    rows = []
    for ev in events:
        for book in ev.get("bookmakers", []):
            for m in book.get("markets", []):
                for o in m.get("outcomes", []):
                    rows.append({
                        "game": f"{ev['away_team']} @ {ev['home_team']}",
                        "commence_utc": ev.get("commence_time"),
                        "book": book.get("key"),
                        "market_key": m["key"],
                        "market": m["key"].replace("_alternate", ""),
                        "is_alt": m["key"].endswith("_alternate"),
                        "player": o.get("description"),
                        "side": o.get("name"),           # Over / Under / Yes / No
                        "line": o.get("point", 0.5),     # anytime TD = at least 1 -> 0.5
                        "price": o.get("price"),
                    })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["market"].isin(STAT_FOR_MARKET)]
    df["line"] = df["line"].fillna(0.5).astype(float)
    df["implied"] = american_to_prob(df["price"])
    return df


# --------------------------------------------------------------------------- market fair prob
def add_market_prob(df: pd.DataFrame) -> pd.DataFrame:
    """No-vig probability where a book posts both sides of the same line; otherwise raw implied."""
    key = ["book", "market", "player", "line"]
    over_side = df["side"].isin(["Over", "Yes"])
    o = df[over_side].set_index(key)["implied"]
    u = df[~over_side].set_index(key)["implied"]
    both = o.to_frame("o").join(u.to_frame("u"), how="inner")
    both = both[~both.index.duplicated()]
    devig_over = (both["o"] / (both["o"] + both["u"]))

    df = df.copy()
    idx = pd.MultiIndex.from_frame(df[key])
    dv = devig_over.reindex(idx).to_numpy()
    df["fair_book"] = np.where(over_side, dv, 1 - dv)
    df["devigged"] = ~np.isnan(df["fair_book"])
    df["fair_book"] = df["fair_book"].fillna(df["implied"])  # one-sided alts keep their vig (conservative)
    return df


# --------------------------------------------------------------------------- player logs
def load_logs(season: int) -> pd.DataFrame:
    import nflreadpy as nfl
    frames = []
    for s in (season - 1, season):
        try:
            d = nfl.load_player_stats(seasons=[s]).to_pandas()
            frames.append(d[d["season_type"].isin(["REG", "POST"])])
        except Exception as e:
            print(f"  ! could not load {s} stats: {e}")
    df = pd.concat(frames, ignore_index=True)
    df["key"] = df["player_display_name"].map(norm_name)
    return df.sort_values(["season", "week"])


def hit_rates(logs, season, market, line, over):
    """Hit rates for one player/market/line. logs = that player's games, oldest first."""
    stat = STAT_FOR_MARKET[market](logs.fillna(0)).to_numpy(dtype=float)
    seas = logs["season"].to_numpy()
    keep = stat != line                      # integer lines: pushes excluded
    hit = (stat > line) if over else (stat < line)

    def rate(mask):
        m = mask & keep
        n = int(m.sum())
        return (hit[m].mean() if n else np.nan), n

    this = seas == season
    last5 = np.zeros(len(stat), bool); last5[-5:] = True
    last10 = np.zeros(len(stat), bool); last10[-10:] = True
    l5, n5 = rate(last5)
    l10, n10 = rate(last10)
    ss, nss = rate(this)
    ls, nls = rate(seas == season - 1)
    recent = stat[this][-5:] if this.any() else stat[-5:]
    return {"L5": l5, "L10": l10, "season_rate": ss, "season_n": nss,
            "last_season_rate": ls, "last_season_n": nls,
            "last5_values": " ".join(str(int(v)) for v in recent),
            # weight this season fully, last season half
            "_blend_hits": hit[this & keep].sum() + 0.5 * hit[(seas == season - 1) & keep].sum(),
            "_blend_n": (this & keep).sum() + 0.5 * ((seas == season - 1) & keep).sum()}


# --------------------------------------------------------------------------- main scoring
def score(odds_df, logs, season):
    odds_df = add_market_prob(odds_df)
    odds_df = odds_df[odds_df["side"].isin(["Over", "Yes", "Under"])]   # skip "No" TD side

    grp = ["game", "market", "is_alt", "player", "side", "line"]
    best = (odds_df.sort_values("price", ascending=False)
            .groupby(grp, as_index=False)
            .agg(best_price=("price", "first"), best_book=("book", "first"),
                 books=("book", "nunique"), market_prob=("fair_book", "median"),
                 devigged=("devigged", "any")))

    by_player = {k: g for k, g in logs.groupby("key")}
    out, missing = [], set()
    for r in best.itertuples(index=False):
        g = by_player.get(norm_name(r.player))
        if g is None or len(g) < MIN_GAMES:
            missing.add(r.player)
            continue
        h = hit_rates(g, season, r.market, r.line, over=r.side != "Under")
        n, hits = h.pop("_blend_n"), h.pop("_blend_hits")
        est = (hits + K_SHRINK * r.market_prob) / (n + K_SHRINK)
        best_implied = float(american_to_prob(r.best_price))
        out.append({**r._asdict(), **h,
                    "position": g["position"].iloc[-1], "team": g["team"].iloc[-1],
                    "best_implied": best_implied, "est_prob": est,
                    "edge": est - best_implied,
                    "fair_odds": float(prob_to_american(est))})
    res = pd.DataFrame(out)
    if missing:
        print(f"  ({len(missing)} players had no/too few nflverse games, skipped: "
              f"{', '.join(sorted(missing)[:8])}{'...' if len(missing) > 8 else ''})")
    return res.sort_values("edge", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=36)
    ap.add_argument("--team", help="only the game involving this team (substring match)")
    ap.add_argument("--markets", default="default", help=f"one of {list(MARKET_SETS)} or comma-separated keys")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--from-log", help="score a saved raw_odds_*.json instead of calling the API")
    ap.add_argument("--min-books", type=int, default=1, help="ignore lines posted by fewer books")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    markets = MARKET_SETS.get(args.markets, args.markets.split(","))
    events = json.loads(Path(args.from_log).read_text()) if args.from_log else pull_odds(args, markets)
    if not events:
        return

    odds = flatten(events)
    if odds.empty:
        sys.exit("No player-prop lines returned (books often post props ~1-2 days before kickoff).")
    print(f"\n{len(odds):,} prices across {odds['book'].nunique()} books. Loading player logs...")
    logs = load_logs(args.season)

    res = score(odds, logs, args.season)
    res = res[res["books"] >= args.min_books]

    DATA.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path = DATA / f"prop_board_{stamp}.csv"
    cols = ["game", "player", "position", "team", "market", "is_alt", "side", "line",
            "best_price", "best_book", "books", "best_implied", "market_prob", "devigged",
            "L5", "L10", "season_rate", "season_n", "last_season_rate", "last_season_n",
            "last5_values", "est_prob", "fair_odds", "edge"]
    res[cols].to_csv(path, index=False)

    show = res.head(args.top).copy()
    show["mkt"] = show["market"].str.replace("player_", "") + np.where(show["is_alt"], " (alt)", "")
    show["bet"] = show["side"] + " " + show["line"].map("{:g}".format)
    show["price"] = show["best_price"].map("{:+.0f}".format) + " " + show["best_book"]
    for c in ["L5", "L10", "season_rate", "best_implied", "est_prob", "edge"]:
        show[c] = (show[c] * 100).map(lambda v: "" if np.isnan(v) else f"{v:.0f}%")
    pd.set_option("display.width", 220)
    print(f"\nTop {len(show)} by estimated edge (full board: {path})\n")
    print(show[["player", "mkt", "bet", "price", "best_implied", "L5", "L10", "season_rate",
                "season_n", "last5_values", "est_prob", "edge"]].to_string(index=False))
    print("\nedge = estimated probability minus the best price's implied probability. "
          "Small samples are shrunk toward the market, so big hit rates on few games won't dominate.")


if __name__ == "__main__":
    main()

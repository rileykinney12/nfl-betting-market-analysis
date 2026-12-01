"""
Project 1: How efficient is the NFL closing line?

Loads every NFL game since 2010 (with closing spreads, totals and moneylines
from nflverse) and answers four questions:

  1. How often do favorites cover, and does it change with spread size?
  2. How often do games go over the total?
  3. Has home-field advantage shrunk, and has the market kept up?
  4. Are moneyline prices (with the vig removed) well calibrated?

Run:  python analyze_closing_lines.py
Outputs go to ./output (charts as PNG, tables as CSV).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np
import pandas as pd

START_SEASON = 2010
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Odds helpers
# ---------------------------------------------------------------------------
def american_to_prob(odds):
    """Convert American odds (e.g. -150, +130) to implied probability."""
    odds = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(odds < 0, -odds / (-odds + 100), 100 / (odds + 100))


def remove_vig(p_home, p_away):
    """Normalize two implied probabilities so they sum to 1 (fair odds)."""
    total = p_home + p_away
    return p_home / total, p_away / total, total - 1  # last value = hold


# ---------------------------------------------------------------------------
# Load and clean data
# ---------------------------------------------------------------------------
def load_games() -> pd.DataFrame:
    df = nfl.load_schedules().to_pandas()
    df = df[(df["season"] >= START_SEASON) & df["result"].notna() & df["spread_line"].notna()].copy()

    # nflverse conventions:
    #   result      = home_score - away_score
    #   spread_line = expected home margin (positive = home favored)
    df["home_fav"] = df["spread_line"] > 0
    df["fav_spread"] = df["spread_line"].abs()

    # Margin relative to the line, from the home team's side
    df["home_ats_margin"] = df["result"] - df["spread_line"]
    df["push"] = df["home_ats_margin"] == 0
    df["home_cover"] = df["home_ats_margin"] > 0

    # Favorite covered? (pick'em games excluded from favorite stats)
    df["fav_cover"] = np.where(df["home_fav"], df["home_cover"], df["home_ats_margin"] < 0)

    # Totals
    df["total_push"] = df["total"] == df["total_line"]
    df["over"] = df["total"] > df["total_line"]

    # Moneyline -> no-vig win probability
    ml = df.dropna(subset=["home_moneyline", "away_moneyline"]).index
    p_h = american_to_prob(df.loc[ml, "home_moneyline"])
    p_a = american_to_prob(df.loc[ml, "away_moneyline"])
    fair_h, _, hold = remove_vig(p_h, p_a)
    df.loc[ml, "home_fair_prob"] = fair_h
    df.loc[ml, "ml_hold"] = hold
    df["home_win"] = (df["result"] > 0).astype(float)
    df.loc[df["result"] == 0, "home_win"] = 0.5  # ties

    return df


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def favorite_cover_by_spread(df):
    d = df[(df["fav_spread"] > 0) & ~df["push"]].copy()
    bins = [0, 3, 6.5, 9.5, 13.5, 100]
    labels = ["0.5-3", "3.5-6.5", "7-9.5", "10-13.5", "14+"]
    d["bucket"] = pd.cut(d["fav_spread"], bins=bins, labels=labels)
    t = d.groupby("bucket", observed=True)["fav_cover"].agg(games="count", cover_rate="mean").reset_index()
    t.loc[len(t)] = ["ALL", len(d), d["fav_cover"].mean()]
    return t


def overs_by_season(df):
    d = df[df["total_line"].notna() & ~df["total_push"]]
    return d.groupby("season")["over"].agg(games="count", over_rate="mean").reset_index()


def home_field_by_season(df):
    d = df[(df["location"] == "Home") & (df["game_type"] == "REG")]
    return (
        d.groupby("season")
        .agg(games=("result", "count"), avg_home_margin=("result", "mean"), avg_home_spread=("spread_line", "mean"))
        .reset_index()
    )


def moneyline_calibration(df):
    d = df.dropna(subset=["home_fair_prob"]).copy()
    d["bucket"] = pd.cut(d["home_fair_prob"], bins=np.linspace(0, 1, 11))
    t = (
        d.groupby("bucket", observed=True)
        .agg(games=("home_win", "count"), predicted=("home_fair_prob", "mean"), actual=("home_win", "mean"))
        .reset_index()
    )
    t["bucket"] = t["bucket"].astype(str)
    return t, d["ml_hold"].mean()


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def chart_fav_cover(t):
    t = t[t["bucket"] != "ALL"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(t["bucket"].astype(str), t["cover_rate"] * 100, color="#2f6db5")
    ax.axhline(50, color="gray", ls="--", lw=1)
    ax.axhline(52.38, color="#c0392b", ls=":", lw=1.2, label="52.4% = break-even at -110")
    for i, (r, n) in enumerate(zip(t["cover_rate"], t["games"])):
        ax.text(i, r * 100 + 0.8, f"{r:.1%}\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(35, 62)
    ax.legend(frameon=False, loc="lower right")
    style(ax, f"Favorite cover rate by closing spread, {START_SEASON}-present", "Favorite's closing spread", "Cover rate (%)")
    fig.tight_layout()
    fig.savefig(OUT / "1_favorite_cover_rate.png", dpi=150)
    plt.close(fig)


def chart_home_field(t):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t["season"], t["avg_home_margin"], marker="o", color="#2f6db5", label="Actual avg home margin")
    ax.plot(t["season"], t["avg_home_spread"], marker="s", color="#e08e0b", label="Avg closing home spread")
    ax.axhline(0, color="gray", lw=0.8)
    ax.legend(frameon=False)
    style(ax, "Home-field advantage: results vs. the market", "Season (regular season, non-neutral sites)", "Points")
    fig.tight_layout()
    fig.savefig(OUT / "2_home_field_advantage.png", dpi=150)
    plt.close(fig)


def chart_calibration(t):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="Perfect calibration")
    ax.scatter(t["predicted"], t["actual"], s=t["games"] / 4, color="#2f6db5", alpha=0.8, label="Actual (size = games)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left")
    style(ax, "Are no-vig moneylines accurate?", "Market win probability (vig removed)", "Actual home win rate")
    fig.tight_layout()
    fig.savefig(OUT / "3_moneyline_calibration.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    df = load_games()
    print(f"Loaded {len(df):,} games ({df['season'].min()}-{df['season'].max()})\n")

    fav = favorite_cover_by_spread(df)
    overs = overs_by_season(df)
    hfa = home_field_by_season(df)
    cal, avg_hold = moneyline_calibration(df)

    fav.to_csv(OUT / "favorite_cover_by_spread.csv", index=False)
    overs.to_csv(OUT / "overs_by_season.csv", index=False)
    hfa.to_csv(OUT / "home_field_by_season.csv", index=False)
    cal.to_csv(OUT / "moneyline_calibration.csv", index=False)

    chart_fav_cover(fav)
    chart_home_field(hfa)
    chart_calibration(cal)

    pd.set_option("display.float_format", "{:.3f}".format)
    print("1) Favorite cover rate by spread (pushes excluded)\n", fav.to_string(index=False), "\n")
    print("2) Over rate, all seasons:", f"{(overs['over_rate'] * overs['games']).sum() / overs['games'].sum():.1%}")
    print(overs.to_string(index=False), "\n")
    print("3) Home-field advantage by season\n", hfa.to_string(index=False), "\n")
    print(f"4) Moneyline calibration (average bookmaker hold: {avg_hold:.1%})\n", cal.to_string(index=False))
    print(f"\nCharts and tables saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()

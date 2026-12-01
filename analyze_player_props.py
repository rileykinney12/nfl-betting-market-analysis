"""
Project 1b: What player stats tell you about NFL player props

Uses nflverse weekly player stats (2018 to now) to answer three questions
that drive passing/rushing/receiving yard and touchdown props:

  1. Skew: how often does a player finish UNDER his recent average?
     (Yardage is right-skewed, so a line set at the average favors the under.)
  2. Predictability: which stats can you actually forecast from recent games?
     (Volume: attempts/carries/targets vs. yards vs. touchdowns.)
  3. Anytime TD: how often does a player score, given his recent usage,
     and what would "fair" (no-vig) odds be?

Only information available BEFORE each game (the player's previous 4 games
that season) is used to set the baseline, so there is no look-ahead bias.

Run:  python analyze_player_props.py
Outputs go to ./output (charts as PNG, tables as CSV).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np
import pandas as pd

SEASONS = list(range(2018, 2027))
LOOKBACK = 4  # games used for the "recent average"
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# stat -> (position filter, minimum recent average to count as a "prop-worthy" player, label)
YARD_STATS = {
    "passing_yards": (["QB"], 180, "QB passing yards"),
    "rushing_yards": (["RB"], 40, "RB rushing yards"),
    "receiving_yards": (["WR", "TE"], 40, "WR/TE receiving yards"),
}


def prob_to_american(p):
    """Fair probability -> American odds (e.g. 0.40 -> +150, 0.60 -> -150)."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)


def fmt_odds(o):
    return f"{o:+.0f}"


# ---------------------------------------------------------------------------
def load_stats() -> pd.DataFrame:
    frames = []
    for season in SEASONS:  # one season at a time, with retries, so a flaky download doesn't kill the run
        for attempt in range(3):
            try:
                frames.append(nfl.load_player_stats(seasons=[season]).to_pandas())
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  ! skipped {season}: {e}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["season_type"] == "REG"].copy()
    df = df[df["position"].isin(["QB", "RB", "WR", "TE"])]
    df["touches"] = df["carries"].fillna(0) + df["targets"].fillna(0)
    df["total_tds"] = df["rushing_tds"].fillna(0) + df["receiving_tds"].fillna(0)
    df["scored"] = df["total_tds"] > 0
    df = df.sort_values(["player_id", "season", "week"])

    # Trailing averages from the player's previous LOOKBACK games in the same season
    cols = ["passing_yards", "rushing_yards", "receiving_yards", "attempts", "carries",
            "targets", "passing_tds", "total_tds", "touches"]
    g = df.groupby(["player_id", "season"])
    for c in cols:
        df[f"{c}_avg"] = g[c].transform(lambda s: s.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).mean())
        df[f"{c}_med"] = g[c].transform(lambda s: s.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).median())
    return df


# ---------------------------------------------------------------------------
def skew_table(df):
    rows = []
    for stat, (pos, min_avg, label) in YARD_STATS.items():
        d = df[df["position"].isin(pos) & (df[f"{stat}_avg"] >= min_avg)]
        d = d[d[stat] != d[f"{stat}_avg"]]
        rows.append({
            "stat": label,
            "player_games": len(d),
            "under_recent_avg": (d[stat] < d[f"{stat}_avg"]).mean(),
            "under_recent_median": (d[stat] < d[f"{stat}_med"]).mean(),
            "season_level_mean": d[stat].mean(),
            "season_level_median": d[stat].median(),
        })
    return pd.DataFrame(rows)


def predictability_table(df):
    """Correlation between a player's recent average and what he does next game."""
    checks = [
        ("QB", "attempts", "Pass attempts"), ("QB", "passing_yards", "Passing yards"), ("QB", "passing_tds", "Passing TDs"),
        ("RB", "carries", "Carries"), ("RB", "rushing_yards", "Rushing yards"), ("RB", "total_tds", "RB touchdowns"),
        ("WR", "targets", "Targets"), ("WR", "receiving_yards", "Receiving yards"), ("WR", "total_tds", "WR touchdowns"),
    ]
    rows = []
    for pos, stat, label in checks:
        d = df[(df["position"] == pos)].dropna(subset=[f"{stat}_avg"])
        # focus on regular contributors at each position
        d = d[d["touches_avg"] >= 8] if pos != "QB" else d[d["attempts_avg"] >= 20]
        rows.append({"position": pos, "stat": label, "games": len(d), "r": d[stat].corr(d[f"{stat}_avg"])})
    return pd.DataFrame(rows)


def anytime_td_table(df):
    d = df[df["position"].isin(["RB", "WR", "TE"])].dropna(subset=["touches_avg"])
    bins = [0, 4, 8, 12, 16, 20, 100]
    labels = ["0-4", "4-8", "8-12", "12-16", "16-20", "20+"]
    d["usage"] = pd.cut(d["touches_avg"], bins=bins, labels=labels, include_lowest=True)
    t = (
        d.groupby(["position", "usage"], observed=True)["scored"]
        .agg(games="count", td_rate="mean").reset_index()
    )
    t = t[t["games"] >= 100]
    t["fair_odds"] = [fmt_odds(o) for o in prob_to_american(t["td_rate"])]
    return t


# ---------------------------------------------------------------------------
def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def chart_skew(t):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(t))
    w = 0.38
    b1 = ax.bar(x - w / 2, t["under_recent_avg"] * 100, w, color="#2f6db5", label=f"Under last-{LOOKBACK} AVERAGE")
    b2 = ax.bar(x + w / 2, t["under_recent_median"] * 100, w, color="#9bbbe0", label=f"Under last-{LOOKBACK} MEDIAN")
    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)
    ax.axhline(50, color="gray", ls="--", lw=1)
    ax.set_xticks(x, t["stat"])
    ax.set_ylim(40, 70)
    ax.legend(frameon=False, loc="upper left")
    style(ax, "Players finish under their recent average more often than not", "", "% of games under the baseline")
    fig.tight_layout()
    fig.savefig(OUT / "4_props_under_recent_average.png", dpi=150)
    plt.close(fig)


def chart_predictability(t):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = {"QB": "#2f6db5", "RB": "#e08e0b", "WR": "#3a9d5d"}
    t = t.iloc[::-1]
    bars = ax.barh(t["stat"], t["r"], color=[colors[p] for p in t["position"]])
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xlim(0, max(t["r"]) * 1.2)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Volume is predictable. Yards less so. TDs barely.", fontsize=13, loc="left", fontweight="bold")
    ax.set_xlabel(f"Correlation: last-{LOOKBACK}-game average vs. next game")
    fig.tight_layout()
    fig.savefig(OUT / "5_props_predictability.png", dpi=150)
    plt.close(fig)


def chart_anytime_td(t):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"RB": "#e08e0b", "WR": "#3a9d5d", "TE": "#8e44ad"}
    for pos, d in t.groupby("position"):
        ax.plot(d["usage"].astype(str), d["td_rate"] * 100, marker="o", color=colors[pos], label=pos)
        for u, r, o in zip(d["usage"].astype(str), d["td_rate"], d["fair_odds"]):
            ax.annotate(o, (u, r * 100), textcoords="offset points", xytext={"TE": (-8, 0), "WR": (8, -2)}.get(pos, (0, 7)), ha={"TE": "right", "WR": "left"}.get(pos, "center"), va="center" if pos != "RB" else "bottom", fontsize=8, color=colors[pos])
    ax.legend(frameon=False)
    style(ax, "Anytime TD rate by recent usage (labels = fair odds)",
          f"Avg touches (carries + targets) over previous {LOOKBACK} games", "Scored a TD (%)")
    fig.tight_layout()
    fig.savefig(OUT / "6_props_anytime_td.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    df = load_stats()
    print(f"Loaded {len(df):,} QB/RB/WR/TE regular-season player-games ({df['season'].min()}-{df['season'].max()})\n")

    skew = skew_table(df)
    pred = predictability_table(df)
    td = anytime_td_table(df)

    skew.to_csv(OUT / "props_skew.csv", index=False)
    pred.to_csv(OUT / "props_predictability.csv", index=False)
    td.to_csv(OUT / "props_anytime_td.csv", index=False)

    chart_skew(skew)
    chart_predictability(pred)
    chart_anytime_td(td)

    pd.set_option("display.float_format", "{:.3f}".format)
    print("1) How often players finish under their recent baseline\n", skew.to_string(index=False), "\n")
    print("2) Predictability (correlation of recent average with next game)\n", pred.to_string(index=False), "\n")
    print("3) Anytime TD rate by recent usage\n", td.to_string(index=False))
    print(f"\nCharts and tables saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()

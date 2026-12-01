# NFL Betting Market Analysis

**How efficiently do sportsbooks price the NFL?** This project tests closing spreads, totals and moneylines across 4,500+ games since 2010, breaks down what drives player props across ~50,000 player-games, and builds a historical dataset of real prop lines going forward.

By Riley Kinney · [Substack](#) · [X](#) · [LinkedIn](#)

---

## Key findings

### 1. The closing spread is nearly impossible to beat
Favorites covered **48.9%** of the time; underdogs **51.1%**. No spread range came close to the **52.4%** needed to break even at -110.

![Favorite cover rate by closing spread](output/1_favorite_cover_rate.png)

### 2. No-vig moneylines are almost perfectly calibrated
After removing the bookmaker's hold (about **3.0%** on average), the market's implied win probabilities line up almost exactly with real outcomes.

![Moneyline calibration](output/3_moneyline_calibration.png)

### 3. Home-field advantage shrank, and the market adjusted
The market cut its home-field number from about **2.4 points** (2010–18) to about **1.6** (2021–present). Home teams covered **49.4%** and **49.3%** in those two periods: the price moved with reality.

![Home-field advantage vs. the market](output/2_home_field_advantage.png)

### 4. Players finish under their recent average more often than not
Against their last-4-game average, QBs went under on passing yards **56%** of the time, RBs **60%** on rushing yards, and WR/TEs **63%** on receiving yards. Yardage is right-skewed, and hot streaks regress.

![Players under their recent average](output/4_props_under_recent_average.png)

### 5. Volume is predictable; touchdowns barely are
A running back's recent carries predict his next game far better (r = 0.53) than his touchdowns (r = 0.19). For wide receivers, recent touchdowns tell you almost nothing (r = 0.05).

![Predictability of player stats](output/5_props_predictability.png)

### 6. Fair anytime-TD odds by usage
Touchdown rates rise steadily with recent usage. An RB averaging 20+ touches scored **52%** of the time (fair odds about -108); one averaging 8–12 touches scored **27%** (about +270).

![Anytime TD rate by recent usage](output/6_props_anytime_td.png)

---

## What's in this repo

| Script | What it does |
| --- | --- |
| `analyze_closing_lines.py` | Cover rates, over rates, home-field trend and moneyline calibration for every NFL game since 2010 |
| `analyze_player_props.py` | Prop skew, stat predictability and anytime-TD rates from weekly player stats since 2018 |
| `log_nfl_props.py` | Saves weekly snapshots of live NFL player-prop lines (passing, rushing, receiving yards, anytime TD) to build a historical dataset |
| `prop_finder.py` | Research tool: compares each posted prop line (main and alternate) across books with the player's hit rate at that exact line, shrinks small samples toward the market's no-vig probability, and ranks where history and price disagree most |

**Coming next:** testing logged prop lines against actual results, and comparing pricing and hold across sportsbooks.

## Methods
- **Data:** nflverse schedules and weekly player stats via [`nflreadpy`](https://github.com/nflverse/nflreadpy); live prop lines from [The Odds API](https://the-odds-api.com).
- **Spreads:** `spread_line` is the expected home margin; cover and over rates exclude pushes.
- **Moneylines:** American odds are converted to implied probabilities, then normalized so both sides sum to 100%.
- **Props:** baselines use only the player's previous 4 games that season, so there is no look-ahead bias.
- The current season is partial, so its numbers are preliminary.

## Run it yourself
Requires Python 3.11+.
```
git clone https://github.com/<your-username>/nfl-betting-market-analysis.git
cd nfl-betting-market-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python analyze_closing_lines.py
python analyze_player_props.py
```
Charts and tables are written to `output/`.

To log prop lines, get a free key at [the-odds-api.com](https://the-odds-api.com), save it in a file named `odds_api_key.txt` in this folder, then run:
```
python log_nfl_props.py --dry-run   # list upcoming games, no credits used
python log_nfl_props.py             # save lines to data/nfl_props_log.csv
python prop_finder.py --dry-run     # prop finder: list games and credit cost
python prop_finder.py --team "Denver Broncos"   # score one game's props (~9 credits)
```
On the free plan (500 credits/month), keep `prop_finder.py` to one or two games a week with `--team` or `--markets yards`.
